# =========================
# BiLSTM Text Classifier Pipe (PyTorch, CUDA, Colab-ready, GPU-fed)
# + inference helper
# + save/load best model so you don't retrain
# =========================
# !pip -q install pandas scikit-learn transformers tqdm

import os, random
import numpy as np
import pandas as pd
from tqdm import tqdm, trange

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from transformers import AutoTokenizer

print("hello world (pytorch pipe)")


# -------------------------
# Repro
# -------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed(42)

assert torch.cuda.is_available(), "CUDA is not available. Check Colab runtime type."
device = torch.device("cuda")
torch.backends.cudnn.benchmark = True  # faster LSTM kernels on fixed shapes
print("Using device:", device, torch.cuda.get_device_name(0))

# -------------------------
# Paths
# -------------------------
DATA_PATH = "/content/drive/MyDrive/nlp-lstm/congress_complete_clean.csv"
SAVE_PATH = "/content/drive/MyDrive/nlp-lstm/bilstm_best.pt"

# -------------------------
# Load data
# -------------------------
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

print(df.head())
print(df["label"].value_counts())

X_train_txt, X_tmp_txt, y_train, y_tmp = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)
X_val_txt, X_test_txt, y_val, y_test = train_test_split(
    X_tmp_txt, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp
)
print("splits:", len(X_train_txt), len(X_val_txt), len(X_test_txt))

# -------------------------
# Tokenizer
# -------------------------
tokenizer_name = "sentence-transformers/all-MiniLM-L6-v2"
tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
max_len = 128


def tokenize_texts(text_list, max_len=128, batch_size=512):
    """Pre-tokenize all texts on CPU in big batches to avoid GPU starvation."""
    input_ids_all = []
    attn_masks_all = []

    for i in tqdm(range(0, len(text_list), batch_size), desc="Tokenizing"):
        batch = text_list[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        input_ids_all.append(enc["input_ids"])
        attn_masks_all.append(enc["attention_mask"])

    return torch.cat(input_ids_all, dim=0), torch.cat(attn_masks_all, dim=0)


X_train_ids, M_train = tokenize_texts(X_train_txt, max_len=max_len)
X_val_ids, M_val = tokenize_texts(X_val_txt, max_len=max_len)
X_test_ids, M_test = tokenize_texts(X_test_txt, max_len=max_len)

y_train_t = torch.tensor(y_train, dtype=torch.long)
y_val_t = torch.tensor(y_val, dtype=torch.long)
y_test_t = torch.tensor(y_test, dtype=torch.long)

train_ds = TensorDataset(X_train_ids, M_train, y_train_t)
val_ds = TensorDataset(X_val_ids, M_val, y_val_t)
test_ds = TensorDataset(X_test_ids, M_test, y_test_t)

batch_size = 256
pin = True

train_loader = DataLoader(
    train_ds,
    batch_size=batch_size,
    shuffle=True,
    num_workers=2,
    pin_memory=pin,
    persistent_workers=True,
)
val_loader = DataLoader(
    val_ds,
    batch_size=batch_size,
    shuffle=False,
    num_workers=2,
    pin_memory=pin,
    persistent_workers=True,
)
test_loader = DataLoader(
    test_ds,
    batch_size=batch_size,
    shuffle=False,
    num_workers=2,
    pin_memory=pin,
    persistent_workers=True,
)


# -------------------------
# Model: trainable embeddings + BiLSTM + masked mean pool
# -------------------------
class BiLSTMTextClassifier(nn.Module):
    def __init__(
        self,
        vocab_size,
        embed_dim=200,
        hidden_size=128,
        num_classes=2,
        dropout=0.2,
        pad_id=0,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.bilstm = nn.LSTM(
            embed_dim, hidden_size, batch_first=True, bidirectional=True
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(2 * hidden_size, num_classes)

    def masked_mean_pool(self, seq_out, mask):
        mask_f = mask.unsqueeze(-1).float()
        summed = (seq_out * mask_f).sum(dim=1)
        denom = mask_f.sum(dim=1).clamp(min=1e-6)
        return summed / denom

    def forward(self, input_ids, attention_mask):
        x = self.embedding(input_ids)  # (B,T,E)
        seq_out, _ = self.bilstm(x)  # (B,T,2H)
        pooled = self.masked_mean_pool(seq_out, attention_mask)
        pooled = self.dropout(pooled)
        return self.head(pooled)


vocab_size = tokenizer.vocab_size
pad_id = tokenizer.pad_token_id or 0

# hyperparams explicitly stored so save/load is exact
embed_dim = 200
hidden_size = 128
num_classes = 2
dropout = 0.2

model = BiLSTMTextClassifier(
    vocab_size=vocab_size,
    embed_dim=embed_dim,
    hidden_size=hidden_size,
    num_classes=num_classes,
    dropout=dropout,
    pad_id=pad_id,
).to(device)

print("Model param device:", next(model.parameters()).device)

# -------------------------
# Train setup (AMP for CUDA)
# -------------------------
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

scaler = torch.cuda.amp.GradScaler()
num_epochs = 10
best_val_acc = 0.0
best_state = None

# -------------------------
# Inference helper
# -------------------------
import torch.nn.functional as F

label_map = {0: "dem", 1: "repub"}


@torch.no_grad()
def predict_texts(text_list, max_len=128, batch_size=64, return_probs=True):
    model.eval()

    all_preds = []
    all_probs = []

    for i in range(0, len(text_list), batch_size):
        batch = text_list[i : i + batch_size]

        enc = tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        logits = model(input_ids, attn_mask)
        probs = F.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)

        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())

    if return_probs:
        return all_preds, all_probs
    return all_preds


# -------------------------
# Save / Load helpers
# -------------------------
def save_best_model(path=SAVE_PATH):
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "tokenizer_name": tokenizer_name,
            "max_len": max_len,
            "vocab_size": vocab_size,
            "pad_id": pad_id,
            "embed_dim": embed_dim,
            "hidden_size": hidden_size,
            "num_classes": num_classes,
            "dropout": dropout,
            "label_map": label_map,
            "best_val_acc": best_val_acc,
        },
        path,
    )
    print("Saved best model to:", path)


def load_best_model(path=SAVE_PATH):
    global tokenizer, tokenizer_name, max_len
    global vocab_size, pad_id, embed_dim, hidden_size, num_classes, dropout
    global model, label_map, best_val_acc

    ckpt = torch.load(path, map_location=device)

    tokenizer_name = ckpt["tokenizer_name"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    max_len = ckpt["max_len"]

    vocab_size = ckpt["vocab_size"]
    pad_id = ckpt["pad_id"]
    embed_dim = ckpt["embed_dim"]
    hidden_size = ckpt["hidden_size"]
    num_classes = ckpt["num_classes"]
    dropout = ckpt["dropout"]

    model = BiLSTMTextClassifier(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        hidden_size=hidden_size,
        num_classes=num_classes,
        dropout=dropout,
        pad_id=pad_id,
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    label_map = ckpt.get("label_map", {0: "dem", 1: "repub"})
    best_val_acc = ckpt.get("best_val_acc", None)

    print("Loaded model from:", path)
    if best_val_acc is not None:
        print("Checkpoint best_val_acc:", best_val_acc)


# If a saved model exists, load it and skip training
if os.path.exists(SAVE_PATH):
    print("Found saved model, loading and skipping training.")
    load_best_model(SAVE_PATH)
    SKIP_TRAINING = True
else:
    SKIP_TRAINING = False


# -------------------------
# Train / Eval loops
# -------------------------
def run_epoch(model, loader, train=True):
    model.train() if train else model.eval()

    losses = []
    preds_list = []
    gold_list = []

    for input_ids, attn_mask, y in loader:
        input_ids = input_ids.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast():
                logits = model(input_ids, attn_mask)
                loss = criterion(logits, y)

            if train:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        losses.append(loss.item())
        preds = torch.argmax(logits, dim=-1)
        preds_list.append(preds.detach().cpu().numpy())
        gold_list.append(y.detach().cpu().numpy())

    preds_all = np.concatenate(preds_list)
    gold_all = np.concatenate(gold_list)
    acc = accuracy_score(gold_all, preds_all)
    return float(np.mean(losses)), acc, preds_all, gold_all


if not SKIP_TRAINING:
    epoch_bar = trange(num_epochs, desc="Epochs", unit="epoch")

    for epoch in epoch_bar:
        train_loss, train_acc, _, _ = run_epoch(model, train_loader, train=True)
        val_loss, val_acc, _, _ = run_epoch(model, val_loader, train=False)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        epoch_bar.set_postfix(
            train_loss=f"{train_loss:.4f}",
            train_acc=f"{train_acc:.4f}",
            val_loss=f"{val_loss:.4f}",
            val_acc=f"{val_acc:.4f}",
            best_val_acc=f"{best_val_acc:.4f}",
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    # save best weights for next session
    save_best_model(SAVE_PATH)

# -------------------------
# Final test eval
# -------------------------
test_loss, test_acc, test_preds, test_gold = run_epoch(model, test_loader, train=False)

print("\nTest loss:", test_loss)
print("Test acc :", test_acc)

print("\nClassification report:")
print(classification_report(test_gold, test_preds, digits=4))

print("\nConfusion matrix:")
print(confusion_matrix(test_gold, test_preds))

# -------------------------
# Save metrics to CSV for later tabling
# -------------------------
RESULT_CSV_PATH = "/content/drive/MyDrive/nlp-lstm/bilstm_metrics.csv"

report_dict = classification_report(test_gold, test_preds, digits=4, output_dict=True)

rows = []
for cls in ["0", "1"]:
    r = report_dict[cls]
    rows.append(
        {
            "split": "test",
            "label": int(cls),
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1-score"],
            "support": r["support"],
            "accuracy": np.nan,
            "loss": np.nan,
            "notes": "per-class",
        }
    )

for key in ["macro avg", "weighted avg"]:
    r = report_dict[key]
    rows.append(
        {
            "split": "test",
            "label": key,
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1-score"],
            "support": r["support"],
            "accuracy": np.nan,
            "loss": np.nan,
            "notes": "summary",
        }
    )

rows.append(
    {
        "split": "test",
        "label": "overall",
        "precision": np.nan,
        "recall": np.nan,
        "f1": np.nan,
        "support": len(test_gold),
        "accuracy": test_acc,
        "loss": test_loss,
        "notes": "overall accuracy/loss",
    }
)

metrics_df = pd.DataFrame(rows)
metrics_df.to_csv(RESULT_CSV_PATH, index=False)
print("\nSaved metrics CSV to:", RESULT_CSV_PATH)
print(metrics_df)

# -------------------------
# Example qualitative inference (optional)
# -------------------------
# new_sents = [
#     "We need to cut taxes and reduce regulation for small businesses.",
#     "Healthcare should be a right and we must expand access for everyone."
# ]
# preds, probs = predict_texts(new_sents)
# for s, p, pr in zip(new_sents, preds, probs):
#     print("TEXT:", s)
#     print("PRED:", label_map[p])
#     print("PROBS:", {"dem": pr[0], "repub": pr[1]})
#     print()
# Naive Bayes Text Classifier Pipe (same task/splits) + save metrics to CSV

import os
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------
# Load + clean data
# -------------------------
# make sure DATA_PATH is defined earlier, same as in your BiLSTM script
df = pd.read_csv(DATA_PATH)

df = df[["post", "party"]].dropna()


def normalize_party(p):
    p = str(p).strip().lower()
    if "repub" in p or p == "r":
        return 1  # Republican
    if "dem" in p or p == "d":
        return 0  # Democrat
    return None


df["label"] = df["party"].apply(normalize_party)
df = df.dropna(subset=["label"])
df["label"] = df["label"].astype(int)

texts = df["post"].tolist()
labels = df["label"].to_numpy()

print(df.head())
print(df["label"].value_counts())

# -------------------------
# Splits
# -------------------------
X_train_txt, X_tmp_txt, y_train, y_tmp = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)
X_val_txt, X_test_txt, y_val, y_test = train_test_split(
    X_tmp_txt, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp
)

print("splits:", len(X_train_txt), len(X_val_txt), len(X_test_txt))

# -------------------------
# Model
# -------------------------
tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),
    max_features=50000,
    min_df=2,
)

nb = MultinomialNB(alpha=1.0)

model = Pipeline(
    [
        ("tfidf", tfidf),
        ("nb", nb),
    ]
)

model.fit(X_train_txt, y_train)


# -------------------------
# Helper: save metrics to CSV (tidy, appendable)
# -------------------------
def save_classification_metrics_to_csv(
    y_true,
    y_pred,
    model_name,
    csv_path,
    split="test",
    loss=None,  # NB doesn't have loss; keep None
    extra=None,  # dict of extra metadata to add to every row
):
    report_dict = classification_report(y_true, y_pred, digits=4, output_dict=True)

    rows = []

    # per-class rows
    for cls in sorted([k for k in report_dict.keys() if k.isdigit()], key=int):
        r = report_dict[cls]
        row = {
            "split": split,
            "model": model_name,
            "label": int(cls),
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1-score"],
            "support": r["support"],
            "accuracy": np.nan,
            "loss": np.nan if loss is None else float(loss),
            "notes": "per-class",
        }
        if extra:
            row.update(extra)
        rows.append(row)

    # summary rows
    for key in ["macro avg", "weighted avg"]:
        r = report_dict[key]
        row = {
            "split": split,
            "model": model_name,
            "label": key,
            "precision": r["precision"],
            "recall": r["recall"],
            "f1": r["f1-score"],
            "support": r["support"],
            "accuracy": np.nan,
            "loss": np.nan if loss is None else float(loss),
            "notes": "summary",
        }
        if extra:
            row.update(extra)
        rows.append(row)

    # overall row
    acc = report_dict["accuracy"]
    row = {
        "split": split,
        "model": model_name,
        "label": "overall",
        "precision": np.nan,
        "recall": np.nan,
        "f1": np.nan,
        "support": len(y_true),
        "accuracy": acc,
        "loss": np.nan if loss is None else float(loss),
        "notes": "overall accuracy/loss",
    }
    if extra:
        row.update(extra)
    rows.append(row)

    out_df = pd.DataFrame(rows)

    # append if exists, else create
    if os.path.exists(csv_path):
        out_df.to_csv(csv_path, mode="a", header=False, index=False)
    else:
        out_df.to_csv(csv_path, index=False)

    return out_df


# -------------------------
# Validation eval
# -------------------------
val_preds = model.predict(X_val_txt)
val_acc = accuracy_score(y_val, val_preds)
print(f"\nVal acc: {val_acc:.4f}")
print("\nVal classification report:")
print(classification_report(y_val, val_preds, digits=4))
print("\nVal confusion matrix:")
print(confusion_matrix(y_val, val_preds))

# -------------------------
# Test eval
# -------------------------
test_preds = model.predict(X_test_txt)
test_acc = accuracy_score(y_test, test_preds)
print(f"\nTest acc: {test_acc:.4f}")
print("\nTest classification report:")
print(classification_report(y_test, test_preds, digits=4))
print("\nTest confusion matrix:")
print(confusion_matrix(y_test, test_preds))

# -------------------------
# Save Results to CSV
# -------------------------
# set this to your shared file if you want NB + BiLSTM in one CSV
RESULT_CSV_PATH = "/content/drive/MyDrive/nlp-lstm/nb_metrics.csv"

# optional metadata you might want later
meta = {"run_seed": 42, "tfidf_ngram": "1-2", "tfidf_max_feat": 50000, "nb_alpha": 1.0}

val_df = save_classification_metrics_to_csv(
    y_true=y_val,
    y_pred=val_preds,
    model_name="naive_bayes",
    csv_path=RESULT_CSV_PATH,
    split="val",
    loss=None,
    extra=meta,
)

test_df = save_classification_metrics_to_csv(
    y_true=y_test,
    y_pred=test_preds,
    model_name="naive_bayes",
    csv_path=RESULT_CSV_PATH,
    split="test",
    loss=None,
    extra=meta,
)

print("\nSaved/updated metrics CSV at:", RESULT_CSV_PATH)
print("\nVal rows written:")
print(val_df)
print("\nTest rows written:")
print(test_df)

# =========================
# NEW CELL: Load model (if needed) + classify new texts
# =========================
import os
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import pandas as pd

SAVE_PATH = "/content/drive/MyDrive/nlp-lstm/bilstm_best.pt"

# 1) Load checkpoint and rebuild model if it's not in memory
if "model" not in globals() or not hasattr(model, "state_dict"):
    assert os.path.exists(SAVE_PATH), f"No saved model at {SAVE_PATH}"

    ckpt = torch.load(SAVE_PATH, map_location=device)

    tokenizer_name = ckpt["tokenizer_name"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    max_len = ckpt["max_len"]

    model = BiLSTMTextClassifier(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt["embed_dim"],
        hidden_size=ckpt["hidden_size"],
        num_classes=ckpt["num_classes"],
        dropout=ckpt["dropout"],
        pad_id=ckpt["pad_id"],
    ).to(device)

    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    label_map = ckpt.get("label_map", {0: "dem", 1: "repub"})
    print("Loaded saved model.")
else:
    model.eval()
    print("Using model already in memory.")


# 2) Prediction function
@torch.no_grad()
def classify(text_list, batch_size=64):
    all_preds, all_probs = [], []

    for i in range(0, len(text_list), batch_size):
        batch = text_list[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        logits = model(input_ids, attn_mask)
        probs = F.softmax(logits, dim=-1)
        preds = probs.argmax(dim=-1)

        all_preds.extend(preds.cpu().tolist())
        all_probs.extend(probs.cpu().tolist())

    return all_preds, all_probs


# 3) Put whatever you want to classify here
new_texts = [
    "We need to cut taxes and reduce regulation for small businesses.",
    "Healthcare should be a right and we must expand access for everyone.",
    "Border security is essential to protect our country.",
]

# 4) Run classification
preds, probs = classify(new_texts)

# 5) Display results
out_df = pd.DataFrame(
    {
        "text": new_texts,
        "pred_label": [label_map[p] for p in preds],
        "p_dem": [pr[0] for pr in probs],
        "p_repub": [pr[1] for pr in probs],
    }
)
out_df

# =========================
# NEW CELL: download file -> run saved BiLSTM -> save per-word preds
# columns: word, pred_label, p_dem, p_repub
# =========================
import os, requests
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

URL = "https://gist.githubusercontent.com/deekayen/4148741/raw/98d35708fa344717d8eee15d11987de6c8e26d7d/1-1000.txt"
SAVE_PATH = "/content/drive/MyDrive/nlp-lstm/bilstm_best.pt"
OUT_CSV = "/content/drive/MyDrive/nlp-lstm/wordlist_predictions.csv"

# 1) load model if needed
if "model" not in globals() or not hasattr(model, "state_dict"):
    assert os.path.exists(SAVE_PATH), f"No saved model at {SAVE_PATH}"
    ckpt = torch.load(SAVE_PATH, map_location=device)

    tokenizer_name = ckpt["tokenizer_name"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    max_len = ckpt["max_len"]

    model = BiLSTMTextClassifier(
        vocab_size=ckpt["vocab_size"],
        embed_dim=ckpt["embed_dim"],
        hidden_size=ckpt["hidden_size"],
        num_classes=ckpt["num_classes"],
        dropout=ckpt["dropout"],
        pad_id=ckpt["pad_id"],
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    label_map = ckpt.get("label_map", {0: "dem", 1: "repub"})
else:
    model.eval()
    label_map = globals().get("label_map", {0: "dem", 1: "repub"})
    tokenizer = globals()["tokenizer"]
    max_len = globals()["max_len"]

# 2) download and parse words
resp = requests.get(URL)
resp.raise_for_status()
words = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
print("Loaded words:", len(words))


# 3) classify in batches
@torch.no_grad()
def classify(text_list, batch_size=128):
    preds, probs = [], []
    for i in range(0, len(text_list), batch_size):
        batch = text_list[i : i + batch_size]
        enc = tokenizer(
            batch,
            padding="max_length",
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        logits = model(input_ids, attn_mask)
        p = F.softmax(logits, dim=-1)
        pr = p.argmax(dim=-1)

        preds.extend(pr.cpu().tolist())
        probs.extend(p.cpu().tolist())
    return preds, probs


preds, probs = classify(words)

# 4) per-word output with requested columns
out_df = pd.DataFrame(
    {
        "word": words,
        "pred_label": [label_map[p] for p in preds],
        "p_dem": [pr[0] for pr in probs],
        "p_repub": [pr[1] for pr in probs],
    }
)

out_df.to_csv(OUT_CSV, index=False)
print("Saved predictions to:", OUT_CSV)
out_df.head()
