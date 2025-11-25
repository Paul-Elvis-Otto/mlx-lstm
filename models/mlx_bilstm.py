import random
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

from mlx_embeddings.utils import load
from tqdm import tqdm, trange
from functools import partial


# ------------------ config ------------------
DATA_PATH = "./data/congress_complete.csv"
SEED = 42

MAX_LEN = 128  # try 64 if still tight
EMBED_BATCH = 64  # embedding batch size
TRAIN_BATCH = 64  # training batch size (keep fixed for compile)
EPOCHS = 10

HIDDEN = 128
DROPOUT = 0.2
LR = 1e-3

EMB_DTYPE = mx.float16  # halves batch memory vs float32
# --------------------------------------------


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    mx.random.seed(seed)


set_seed(SEED)


# ----- load & prep data -----
df = pd.read_csv(DATA_PATH)
df = df[["post", "party"]].dropna()


def normalize_party(p):
    p = str(p).strip().lower()
    if "repub" in p or p == "r":
        return 1
    if "dem" in p or p == "d":
        return 0
    return None


df["label"] = df["party"].apply(normalize_party)
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)

texts = df["post"].tolist()
labels = df["label"].to_numpy()

X_train_txt, X_tmp_txt, y_train, y_tmp = train_test_split(
    texts, labels, test_size=0.2, random_state=SEED, stratify=labels
)
X_val_txt, X_test_txt, y_val, y_test = train_test_split(
    X_tmp_txt, y_tmp, test_size=0.5, random_state=SEED, stratify=y_tmp
)

print(f"train/val/test sizes: {len(X_train_txt)}, {len(X_val_txt)}, {len(X_test_txt)}")


# ----- embeddings model -----
emb_model_name = "mlx-community/all-MiniLM-L6-v2-4bit"
emb_model, tokenizer = load(emb_model_name)


def batch_iterate_text(
    batch_size,
    text_list,
    y_np,
    shuffle=True,
    drop_last=False,
):
    """
    Yields (Xb, yb, Mb) where:
      Xb: (B, T, D) token embeddings
      Mb: (B, T) attention mask
      yb: (B,) class indices
    Embeddings are computed on-the-fly to avoid RAM blowups.
    """
    n = len(text_list)
    idx = np.arange(n)
    if shuffle:
        np.random.shuffle(idx)

    end = n - (n % batch_size) if drop_last else n

    for s in range(0, end, batch_size):
        batch_ids = idx[s : s + batch_size]
        batch_texts = [text_list[i] for i in batch_ids]

        inputs = tokenizer.batch_encode_plus(
            batch_texts,
            return_tensors="mlx",
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
        )

        outputs = emb_model(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )

        Xb = mx.stop_gradient(outputs.last_hidden_state).astype(EMB_DTYPE)  # (B,T,D)
        Mb = inputs["attention_mask"].astype(mx.int32)  # (B,T)
        yb = mx.array(y_np[batch_ids], dtype=mx.int32)  # (B,)

        # materialize per batch so graphs don't accumulate
        mx.eval(Xb, Mb, yb)

        yield Xb, yb, Mb


# ----- model -----
class LSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.xh_to_gates = nn.Linear(input_size + hidden_size, 4 * hidden_size)

    def __call__(self, x_t, state):
        h_prev, c_prev = state
        xh = mx.concatenate([x_t, h_prev], axis=-1)
        gates = self.xh_to_gates(xh)
        i, f, o, g = mx.split(gates, 4, axis=-1)

        i = mx.sigmoid(i)
        f = mx.sigmoid(f)
        o = mx.sigmoid(o)
        g = mx.tanh(g)

        c_t = f * c_prev + i * g
        h_t = o * mx.tanh(c_t)
        return h_t, c_t


class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = LSTMCell(input_size, hidden_size)

    def __call__(self, x):
        B, T, _ = x.shape
        h = mx.zeros((B, self.hidden_size), dtype=mx.float32)
        c = mx.zeros((B, self.hidden_size), dtype=mx.float32)

        outputs = []
        for t in range(T):
            h, c = self.cell(x[:, t, :], (h, c))
            outputs.append(h)

        return mx.stack(outputs, axis=1), (h, c)


class BiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.fwd = LSTM(input_size, hidden_size)
        self.bwd = LSTM(input_size, hidden_size)

    def __call__(self, x):
        B, T, _ = x.shape

        fwd_out, _ = self.fwd(x)

        rev_idx = mx.arange(T - 1, -1, -1, dtype=mx.int32)
        x_rev = mx.take(x, rev_idx, axis=1)

        bwd_out_rev, _ = self.bwd(x_rev)
        bwd_out = mx.take(bwd_out_rev, rev_idx, axis=1)

        return mx.concatenate([fwd_out, bwd_out], axis=-1)  # (B, T, 2H)


class BiLSTMTextClassifier(nn.Module):
    def __init__(self, embedding_dim, hidden_size, num_classes, dropout=0.1):
        super().__init__()
        self.bilstm = BiLSTM(embedding_dim, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden_size, num_classes)

    def pool(self, seq_out, mask):
        mask_f = mask.astype(mx.float32)[..., None]
        summed = mx.sum(seq_out * mask_f, axis=1)
        denom = mx.maximum(mx.sum(mask_f, axis=1), 1e-6)
        return summed / denom

    def __call__(self, x, mask):
        # zero out padding before recurrence
        x = x * mask.astype(mx.float32)[..., None]
        seq_out = self.bilstm(x)
        pooled = self.pool(seq_out, mask)
        pooled = self.dropout(pooled)
        return self.head(pooled)


# infer embedding dim from one tiny batch

_tmp_Xb, _tmp_yb, _tmp_Mb = next(
    batch_iterate_text(2, X_train_txt[:2], y_train[:2], shuffle=False)
)
embedding_dim = _tmp_Xb.shape[-1]
del _tmp_Xb, _tmp_yb, _tmp_Mb

model = BiLSTMTextClassifier(
    embedding_dim=embedding_dim,
    hidden_size=HIDDEN,
    num_classes=2,
    dropout=DROPOUT,
)
mx.eval(model.parameters())

optimizer = optim.Adam(learning_rate=LR)


def loss_fn(model, X, y, mask):
    logits = model(X, mask)
    return mx.mean(nn.losses.cross_entropy(logits, y))


loss_and_grad = nn.value_and_grad(model, loss_fn)


# compiled training step (stateful)
state = [model.state, optimizer.state]


@partial(mx.compile, inputs=state, outputs=state)
def step(Xb, yb, Mb):
    loss, grads = loss_and_grad(model, Xb, yb, Mb)
    optimizer.update(model, grads)
    return loss


def eval_split(texts_split, y_split):
    model.train(False)
    preds, losses = [], []

    for Xb, yb, Mb in batch_iterate_text(
        TRAIN_BATCH, texts_split, y_split, shuffle=False, drop_last=False
    ):
        logits = model(Xb, Mb)
        loss = mx.mean(nn.losses.cross_entropy(logits, yb))
        mx.eval(loss, logits)

        losses.append(loss.item())
        preds.append(np.array(mx.argmax(logits, axis=-1)))

    preds = np.concatenate(preds) if preds else np.array([], dtype=int)
    return float(np.mean(losses)) if losses else 0.0, preds


# ----- train loop -----
train_steps = len(X_train_txt) // TRAIN_BATCH  # drop_last=True so fixed steps
val_steps = (len(X_val_txt) + TRAIN_BATCH - 1) // TRAIN_BATCH

epoch_bar = trange(EPOCHS, desc="Epochs", unit="epoch")
for epoch in epoch_bar:
    model.train(True)
    train_losses = []

    train_bar = tqdm(
        batch_iterate_text(
            TRAIN_BATCH, X_train_txt, y_train, shuffle=True, drop_last=True
        ),
        total=train_steps,
        leave=False,
        desc=f"Train {epoch + 1}/{EPOCHS}",
    )

    for Xb, yb, Mb in train_bar:
        loss = step(Xb, yb, Mb)
        mx.eval(state, loss)

        train_losses.append(loss.item())
        train_bar.set_postfix(train_loss=np.mean(train_losses))

    val_loss, val_preds = eval_split(X_val_txt, y_val)
    val_acc = accuracy_score(y_val, val_preds)

    epoch_bar.set_postfix(
        train_loss=f"{np.mean(train_losses):.4f}",
        val_loss=f"{val_loss:.4f}",
        val_acc=f"{val_acc:.4f}",
    )


# ----- test -----
test_loss, test_preds = eval_split(X_test_txt, y_test)
test_acc = accuracy_score(y_test, test_preds)

print("\nTest results")
print("loss:", test_loss, "acc:", test_acc)
print(confusion_matrix(y_test, test_preds))
print(classification_report(y_test, test_preds, digits=4))
