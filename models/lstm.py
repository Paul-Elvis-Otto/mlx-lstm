import re
import random
import numpy as np
import pandas as pd
from collections import Counter
from dataclasses import dataclass, asdict
from typing import Dict, Tuple, List
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score
from tqdm import tqdm
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

data = pd.read_csv(
    "./data/long_house_RD_clean.csv"
)  # Replace with your actual data loading method


# ==================== Configuration ====================
@dataclass
class ModelConfig:
    """Hyperparameters for model architecture"""

    vocab_size: int
    emb_dim: int = 100
    hidden_dim: int = 128
    num_layers: int = 2
    bidirectional: bool = True
    dropout: float = 0.3
    padding_idx: int = 0


@dataclass
class TrainingConfig:
    """Hyperparameters for training"""

    batch_size: int = 1024
    learning_rate: float = 1e-4
    num_epochs: int = 6
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    patience: int = 3  # Early stopping patience
    lr_scheduler_factor: float = 0.5
    lr_scheduler_patience: int = 1
    seed: int = 42


@dataclass
class DataConfig:
    """Data preprocessing configuration"""

    min_freq: int = 2
    test_size: float = 0.2
    valid_size: float = 0.5  # Of the test_size portion
    seed: int = 42


# ==================== Utility Functions ====================
def set_seed(seed: int):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Get the best available device"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ==================== Data Processing ====================
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_#@']+")
PAD_TOKEN, UNK_TOKEN = "<pad>", "<unk>"


def tokenize(text: str) -> List[str]:
    """Tokenize text"""
    return TOKEN_PATTERN.findall(str(text).lower())


class Vocabulary:
    """Vocabulary builder and manager"""

    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.itos = [PAD_TOKEN, UNK_TOKEN]
        self.stoi = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        self.PAD_IDX = 0
        self.UNK_IDX = 1

    def build_from_texts(self, texts: List[str]):
        """Build vocabulary from texts"""
        counter = Counter()
        for text in texts:
            tokens = tokenize(text)
            if tokens:
                counter.update(tokens)

        words = [w for w, c in counter.items() if c >= self.min_freq]
        self.itos.extend(words)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, tokens: List[str]) -> torch.Tensor:
        """Convert tokens to indices"""
        return torch.tensor(
            [self.stoi.get(t, self.UNK_IDX) for t in tokens], dtype=torch.long
        )

    def __len__(self):
        return len(self.itos)


class TweetsDataset(Dataset):
    """Dataset for tweet classification"""

    def __init__(self, texts: List[str], labels: List[int], vocab: Vocabulary):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx: int):
        tokens = tokenize(self.texts[idx])
        if not tokens:
            tokens = [UNK_TOKEN]
        encoded = self.vocab.encode(tokens)
        label = torch.tensor(self.labels[idx], dtype=torch.float)
        return encoded, label


def collate_fn(batch, pad_idx: int):
    """Collate function for DataLoader"""
    seqs, labels = zip(*batch)
    seqs_padded = pad_sequence(seqs, batch_first=True, padding_value=pad_idx)
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    labels = torch.stack(labels)
    return seqs_padded, lengths, labels


def prepare_data(df: pd.DataFrame, data_config: DataConfig):
    """Prepare train/valid/test splits and vocabulary"""
    # Filter and prepare data
    df = df.dropna(subset=["post", "party"]).reset_index(drop=True)
    label2id = {"democrat": 0, "republican": 1}
    df = df[df["party"].isin(label2id)].reset_index(drop=True)
    df["label"] = df["party"].map(label2id)
    df = df[df["post"].astype(str).str.strip().ne("")].copy()

    # Split data
    train_df, temp_df = train_test_split(
        df,
        test_size=data_config.test_size,
        stratify=df["label"],
        random_state=data_config.seed,
    )
    valid_df, test_df = train_test_split(
        temp_df,
        test_size=data_config.valid_size,
        stratify=temp_df["label"],
        random_state=data_config.seed,
    )

    # Build vocabulary
    vocab = Vocabulary(min_freq=data_config.min_freq)
    vocab.build_from_texts(train_df["post"].tolist())

    return train_df, valid_df, test_df, vocab


# ==================== Model ====================
class LSTMClassifier(nn.Module):
    """LSTM-based text classifier"""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.embedding = nn.Embedding(
            config.vocab_size, config.emb_dim, padding_idx=config.padding_idx
        )

        self.lstm = nn.LSTM(
            config.emb_dim,
            config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(config.dropout)

        lstm_output_dim = config.hidden_dim * (2 if config.bidirectional else 1)
        self.fc = nn.Linear(lstm_output_dim, 1)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # Embedding
        emb = self.embedding(input_ids)

        # Pack sequence
        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )

        # LSTM
        _, (h_n, _) = self.lstm(packed)

        # Get final hidden state
        if self.config.bidirectional:
            h = torch.cat([h_n[-2], h_n[-1]], dim=1)
        else:
            h = h_n[-1]

        # Classification
        h = self.dropout(h)
        logits = self.fc(h).squeeze(1)

        return logits


# ==================== Training ====================
class Trainer:
    """Trainer class for model training and evaluation"""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        config: TrainingConfig,
        device: torch.device,
        pos_weight: float = 1.0,
    ):
        self.model = model
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.config = config
        self.device = device

        # Loss function
        self.criterion = nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(pos_weight, device=device)
        )

        # Optimizer
        self.optimizer = torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )

        # Scheduler
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=config.lr_scheduler_factor,
            patience=config.lr_scheduler_patience,
        )

        # History
        self.history = {
            "train_loss": [],
            "valid_loss": [],
            "train_acc": [],
            "valid_acc": [],
            "train_f1": [],
            "valid_f1": [],
        }

        self.best_f1 = -1.0
        self.best_state = None
        self.epochs_no_improve = 0

    def train_epoch(self) -> Tuple[float, float, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        y_true, y_pred = [], []

        loop = tqdm(self.train_loader, desc="Training", leave=False)
        for batch_idx, (input_ids, lengths, labels) in enumerate(loop):
            input_ids = input_ids.to(self.device)
            lengths = lengths.to(self.device)
            labels = labels.to(self.device)

            # Forward pass
            logits = self.model(input_ids, lengths)
            loss = self.criterion(logits, labels)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
            self.optimizer.step()

            # Metrics
            total_loss += loss.item() * input_ids.size(0)
            probs = torch.sigmoid(logits).detach().cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            y_pred.extend(preds.tolist())
            y_true.extend(labels.cpu().numpy().astype(int).tolist())

            loop.set_postfix(loss=loss.item())

        avg_loss = total_loss / len(self.train_loader.dataset)
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        return avg_loss, acc, f1

    @torch.no_grad()
    def validate(self) -> Tuple[float, float, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0.0
        y_true, y_pred = [], []

        for input_ids, lengths, labels in tqdm(
            self.valid_loader, desc="Validating", leave=False
        ):
            input_ids = input_ids.to(self.device)
            lengths = lengths.to(self.device)
            labels = labels.to(self.device)

            logits = self.model(input_ids, lengths)
            loss = self.criterion(logits, labels)

            total_loss += loss.item() * input_ids.size(0)
            probs = torch.sigmoid(logits).cpu().numpy()
            preds = (probs >= 0.5).astype(int)
            y_pred.extend(preds.tolist())
            y_true.extend(labels.cpu().numpy().astype(int).tolist())

        avg_loss = total_loss / len(self.valid_loader.dataset)
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        return avg_loss, acc, f1

    def train(self) -> Dict:
        """Full training loop with early stopping"""
        print(f"\nTraining for {self.config.num_epochs} epochs...")
        print(f"Device: {self.device}")

        for epoch in range(1, self.config.num_epochs + 1):
            # Train
            train_loss, train_acc, train_f1 = self.train_epoch()

            # Validate
            valid_loss, valid_acc, valid_f1 = self.validate()

            # Scheduler step
            self.scheduler.step(valid_f1)

            # Save history
            self.history["train_loss"].append(train_loss)
            self.history["valid_loss"].append(valid_loss)
            self.history["train_acc"].append(train_acc)
            self.history["valid_acc"].append(valid_acc)
            self.history["train_f1"].append(train_f1)
            self.history["valid_f1"].append(valid_f1)

            # Check for improvement
            if valid_f1 > self.best_f1:
                self.best_f1 = valid_f1
                self.best_state = {
                    k: v.cpu().clone() for k, v in self.model.state_dict().items()
                }
                self.epochs_no_improve = 0
                improved = "✓"
            else:
                self.epochs_no_improve += 1
                improved = ""

            # Print progress
            print(
                f"Epoch {epoch:02d} {improved} | "
                f"Train: loss={train_loss:.4f} acc={train_acc:.3f} f1={train_f1:.3f} | "
                f"Valid: loss={valid_loss:.4f} acc={valid_acc:.3f} f1={valid_f1:.3f} | "
                f"LR={self.optimizer.param_groups[0]['lr']:.6f}"
            )

            # Early stopping
            if self.epochs_no_improve >= self.config.patience:
                print(f"\nEarly stopping triggered after {epoch} epochs")
                break

        # Load best model
        if self.best_state:
            self.model.load_state_dict(
                {k: v.to(self.device) for k, v in self.best_state.items()}
            )
            print(f"\nLoaded best model with F1={self.best_f1:.4f}")

        return self.history

    def plot_history(self):
        """Plot training curves"""
        epochs = range(1, len(self.history["train_loss"]) + 1)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

        # Loss
        ax1.plot(epochs, self.history["train_loss"], label="Train Loss", marker="o")
        ax1.plot(epochs, self.history["valid_loss"], label="Valid Loss", marker="s")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Training vs Validation Loss")
        ax1.legend()
        ax1.grid(True, linestyle="--", alpha=0.4)

        # F1 Score
        ax2.plot(epochs, self.history["train_f1"], label="Train F1", marker="o")
        ax2.plot(epochs, self.history["valid_f1"], label="Valid F1", marker="s")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("F1 Score")
        ax2.set_title("Training vs Validation F1")
        ax2.legend()
        ax2.grid(True, linestyle="--", alpha=0.4)

        plt.tight_layout()
        plt.show()


# ==================== Evaluation ====================
@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    label_names: List[str] = None,
):
    """Evaluate model on test set"""
    model.eval()
    y_true, y_pred, y_probs = [], [], []

    for input_ids, lengths, labels in tqdm(dataloader, desc="Evaluating"):
        input_ids = input_ids.to(device)
        lengths = lengths.to(device)

        logits = model(input_ids, lengths)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= 0.5).astype(int)

        y_probs.extend(probs.tolist())
        y_pred.extend(preds.tolist())
        y_true.extend(labels.numpy().astype(int).tolist())

    # Print metrics
    print(f"\nAccuracy: {accuracy_score(y_true, y_pred):.4f}")
    print(f"F1 Score: {f1_score(y_true, y_pred, zero_division=0):.4f}")

    if label_names:
        print("\nClassification Report:")
        print(
            classification_report(
                y_true, y_pred, target_names=label_names, zero_division=0
            )
        )

    return y_true, y_pred, y_probs


# ==================== Hyperparameter Search ====================
def grid_search(
    df: pd.DataFrame,
    param_grid: Dict,
    data_config: DataConfig,
    base_model_config: ModelConfig,
    base_training_config: TrainingConfig,
):
    """Simple grid search over hyperparameters"""
    from itertools import product

    # Prepare data once
    train_df, valid_df, test_df, vocab = prepare_data(df, data_config)

    # Get keys and values
    keys = list(param_grid.keys())
    values = list(param_grid.values())

    results = []

    # Iterate over all combinations
    for combination in product(*values):
        params = dict(zip(keys, combination))
        print(f"\n{'=' * 60}")
        print(f"Testing parameters: {params}")
        print(f"{'=' * 60}")

        # Update configs
        model_config = ModelConfig(
            vocab_size=len(vocab),
            **{
                k: v
                for k, v in params.items()
                if k
                in ["emb_dim", "hidden_dim", "num_layers", "bidirectional", "dropout"]
            },
        )

        training_config = TrainingConfig(
            **{
                **asdict(base_training_config),
                **{
                    k: v
                    for k, v in params.items()
                    if k in ["learning_rate", "batch_size", "num_epochs"]
                },
            }
        )

        # Create data loaders
        device = get_device()
        set_seed(training_config.seed)

        train_ds = TweetsDataset(
            train_df["post"].tolist(), train_df["label"].tolist(), vocab
        )
        valid_ds = TweetsDataset(
            valid_df["post"].tolist(), valid_df["label"].tolist(), vocab
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=training_config.batch_size,
            shuffle=True,
            collate_fn=lambda b: collate_fn(b, vocab.PAD_IDX),
        )
        valid_loader = DataLoader(
            valid_ds,
            batch_size=training_config.batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_fn(b, vocab.PAD_IDX),
        )

        # Create and train model
        model = LSTMClassifier(model_config).to(device)

        pos_ratio = float((train_df["label"] == 1).mean())
        pos_weight = (1.0 - pos_ratio) / pos_ratio if 0 < pos_ratio < 1 else 1.0

        trainer = Trainer(
            model, train_loader, valid_loader, training_config, device, pos_weight
        )
        history = trainer.train()

        # Record results
        result = {
            **params,
            "best_valid_f1": trainer.best_f1,
            "final_train_f1": history["train_f1"][-1],
            "final_valid_f1": history["valid_f1"][-1],
        }
        results.append(result)

        print(f"\nResult: Valid F1 = {trainer.best_f1:.4f}")

    # Sort by best validation F1
    results = sorted(results, key=lambda x: x["best_valid_f1"], reverse=True)

    print(f"\n{'=' * 60}")
    print("GRID SEARCH RESULTS (sorted by validation F1)")
    print(f"{'=' * 60}")
    for i, result in enumerate(results, 1):
        print(f"\n{i}. F1={result['best_valid_f1']:.4f} | {result}")

    return results


# ==================== Main Training Function ====================
def train_model(
    df: pd.DataFrame,
    model_config: ModelConfig = None,
    training_config: TrainingConfig = None,
    data_config: DataConfig = None,
):
    """Main function to train a single model"""
    # Set defaults
    data_config = data_config or DataConfig()
    training_config = training_config or TrainingConfig()

    # Set seed
    set_seed(training_config.seed)
    device = get_device()
    print(f"Using device: {device}")

    # Prepare data
    print("Preparing data...")
    train_df, valid_df, test_df, vocab = prepare_data(df, data_config)
    print(f"Vocab size: {len(vocab)}")
    print(f"Train: {len(train_df)} | Valid: {len(valid_df)} | Test: {len(test_df)}")

    # Set model config
    if model_config is None:
        model_config = ModelConfig(vocab_size=len(vocab), padding_idx=vocab.PAD_IDX)
    else:
        model_config.vocab_size = len(vocab)
        model_config.padding_idx = vocab.PAD_IDX

    # Create datasets
    train_ds = TweetsDataset(
        train_df["post"].tolist(), train_df["label"].tolist(), vocab
    )
    valid_ds = TweetsDataset(
        valid_df["post"].tolist(), valid_df["label"].tolist(), vocab
    )
    test_ds = TweetsDataset(test_df["post"].tolist(), test_df["label"].tolist(), vocab)

    # Create dataloaders
    train_loader = DataLoader(
        train_ds,
        batch_size=training_config.batch_size,
        shuffle=True,
        collate_fn=lambda b: collate_fn(b, vocab.PAD_IDX),
    )
    valid_loader = DataLoader(
        valid_ds,
        batch_size=training_config.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, vocab.PAD_IDX),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=training_config.batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_fn(b, vocab.PAD_IDX),
    )

    # Create model
    model = LSTMClassifier(model_config).to(device)
    print("\nModel architecture:")
    print(model)
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Calculate class weights
    pos_ratio = float((train_df["label"] == 1).mean())
    pos_weight = (1.0 - pos_ratio) / pos_ratio if 0 < pos_ratio < 1 else 1.0
    print(
        f"Class distribution: {pos_ratio:.2%} Republican | Pos weight: {pos_weight:.3f}"
    )

    # Train
    trainer = Trainer(
        model, train_loader, valid_loader, training_config, device, pos_weight
    )
    history = trainer.train()
    trainer.plot_history()

    # Evaluate on test set
    print("\n" + "=" * 60)
    print("TEST SET EVALUATION")
    print("=" * 60)
    evaluate_model(model, test_loader, device, label_names=["democrat", "republican"])

    return model, vocab, trainer, history


# ==================== Usage Examples ====================
if __name__ == "__main__":
    # Assuming 'data' is your DataFrame with 'post' and 'party' columns

    # Example 1: Train with default parameters
    # model, vocab, trainer, history = train_model(data)

    # Example 2: Train with custom parameters
    model, vocab, trainer, history = train_model(
        data,
        model_config=ModelConfig(
            vocab_size=0,  # Will be set automatically
            emb_dim=128,
            hidden_dim=256,
            num_layers=3,
            bidirectional=True,
            dropout=0.4,
        ),
        training_config=TrainingConfig(
            batch_size=512, learning_rate=0.001, num_epochs=10, patience=3
        ),
    )

    # Example 3: Grid search over hyperparameters
    param_grid = {
        "hidden_dim": [128, 256, 512],
        "num_layers": [1, 2, 3],
        "learning_rate": [1e-4, 5e-4, 1e-3],
        "dropout": [0.2, 0.3, 0.5],
    }
    results = grid_search(
        data,
        param_grid,
        data_config=DataConfig(),
        base_model_config=ModelConfig(vocab_size=0),
        base_training_config=TrainingConfig(num_epochs=6),
    )

    pass
