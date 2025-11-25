import numpy as np
import pandas as pd
from tqdm import trange

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

DATA_PATH = "./data/congress_complete.csv"


# -------------------------
# Load + clean data
# -------------------------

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
# Same splits as BiLSTM pipe
# -------------------------
X_train_txt, X_tmp_txt, y_train, y_tmp = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)
X_val_txt, X_test_txt, y_val, y_test = train_test_split(
    X_tmp_txt, y_tmp, test_size=0.5, random_state=42, stratify=y_tmp
)

print("splits:", len(X_train_txt), len(X_val_txt), len(X_test_txt))

# -------------------------
# Model: TF-IDF -> Naive Bayes
# -------------------------
# TF-IDF settings are reasonable defaults; tweak if desired.
tfidf = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2),  # unigrams + bigrams
    max_features=50000,  # cap vocab size
    min_df=2,  # ignore ultra-rare features
)

# Two common NB variants for text:
# - MultinomialNB: classic baseline
# - ComplementNB: often better for imbalanced/long-tail text
nb = MultinomialNB(alpha=1.0)
# nb = ComplementNB(alpha=1.0)  # uncomment to try ComplementNB

model = Pipeline(
    [
        ("tfidf", tfidf),
        ("nb", nb),
    ]
)

# -------------------------
# Train
# -------------------------
model.fit(X_train_txt, y_train)

# -------------------------
# Validate
# -------------------------
val_preds = model.predict(X_val_txt)
val_acc = accuracy_score(y_val, val_preds)
print("\nVal acc:", val_acc)
print("\nVal classification report:")
print(classification_report(y_val, val_preds, digits=4))
print("\nVal confusion matrix:")
print(confusion_matrix(y_val, val_preds))

# -------------------------
# Test
# -------------------------
test_preds = model.predict(X_test_txt)
test_acc = accuracy_score(y_test, test_preds)
print("\nTest acc:", test_acc)
print("\nTest classification report:")
print(classification_report(y_test, test_preds, digits=4))
print("\nTest confusion matrix:")
print(confusion_matrix(y_test, test_preds))
