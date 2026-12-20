
from pathlib import Path

import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = ROOT / "results"   # [추가] 학습 기록 저장 위치

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001


class ActionMLP(nn.Module):
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)


def save_history(history):
    """[추가] epoch별 loss / accuracy를 csv와 그래프로 저장 (overfitting 분석용)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    keys = ["train_loss", "train_acc", "val_loss", "val_acc"]
    with open(RESULTS_DIR / "training_history.csv", "w", encoding="utf-8") as f:
        f.write("epoch," + ",".join(keys) + "\n")
        for i in range(len(history["train_loss"])):
            f.write(f"{i + 1}," + ",".join(f"{history[k][i]:.4f}" for k in keys) + "\n")

    ep = np.arange(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(ep, history["train_loss"], label="train")
    ax[0].plot(ep, history["val_loss"], label="validation")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, history["train_acc"], label="train")
    ax[1].plot(ep, history["val_acc"], label="validation")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].set_ylim(0, 1.05)
    ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "training_curve.png", dpi=150)
    plt.close(fig)
    print(f"Saved → {RESULTS_DIR / 'training_curve.png'}")


def main():
    torch.manual_seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print("Device:", device)

    # Load dataset
    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.long)
    )

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE
    )

    # Create MLP model
    # num_classes is read from labels.json (default 2 breaks with 3+ classes)
    with open(DATA_DIR / "labels.json", "r", encoding="utf-8") as f:
        labels = json.load(f)
    print("Classes:", labels)
    model = ActionMLP(num_classes=len(labels)).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_acc = -1.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    for epoch in range(EPOCHS):

        # Training
        model.train()
        train_loss = 0.0
        train_correct = 0

        for X, y in train_loader:
            X, y = X.to(device), y.to(device)

            optimizer.zero_grad()

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y)
            train_correct += (
                logits.argmax(dim=1) == y
            ).sum().item()

        # Validation
        model.eval()
        val_loss = 0.0
        val_correct = 0

        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)

                logits = model(X)
                loss = criterion(logits, y)

                val_loss += loss.item() * len(y)
                val_correct += (
                    logits.argmax(dim=1) == y
                ).sum().item()

        train_loss /= len(train_dataset)
        val_loss /= len(val_dataset)

        train_acc = train_correct / len(train_dataset)
        val_acc = val_correct / len(val_dataset)

        for k, v in zip(history, (train_loss, train_acc, val_loss, val_acc)):
            history[k].append(v)

        print(
            f"Epoch {epoch + 1:02d}/{EPOCHS} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_acc:.3f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_acc:.3f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc

            torch.save(
                model.state_dict(),
                MODEL_DIR / "best_mlp.pth"
            )

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_acc:.3f}")
    save_history(history)


if __name__ == "__main__":
    main()
