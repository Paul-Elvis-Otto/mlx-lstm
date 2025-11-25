# BiLSTM Text Classifier Pipe For Torch/ cuda based systems
# Generated with llm from the ./models/mlx_bilstm.py
# runs in google colab environment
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
# Reproducibility + CUDA setup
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
# Load + clean data
# -------------------------
DATA_PATH = "/content/drive/MyDrive/nlp-lstm/congress_complete_clean.csv"  # change to /content/... in Colab if needed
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
# Tokenizer (IDs only; embeddings are trainable)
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

batch_size = 256  # bigger batch helps GPU utilization on A100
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

model = BiLSTMTextClassifier(vocab_size, pad_id=pad_id).to(device)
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


epoch_bar = trange(num_epochs, desc="Epochs", unit="epoch")

for epoch in epoch_bar:
    train_loss, train_acc, _, _ = run_epoch(model, train_loader, train=True)
    val_loss, val_acc, _, _ = run_epoch(model, val_loader, train=False)

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        # keep best weights on GPU; no cpu clone each epoch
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
