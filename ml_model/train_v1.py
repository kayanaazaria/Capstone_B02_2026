from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import CNN1D_GRU_FallDetector



DATA_PATH = Path("../preprocessing/processed/v1/shared_filtered/v1_split.npz")
CHECKPOINT_DIR = Path("../models_checkpoints")
BEST_MODEL_PATH = CHECKPOINT_DIR / "best_model_v1.pt"


def train_model():
    # 1. Device Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")

    # 2. Load Split Data
    data_path = DATA_PATH

    if not data_path.exists():
        raise FileNotFoundError(
            f"File {data_path} not found. Run split_v1.py first."
        )

    data = np.load(data_path)

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    # Convert to PyTorch Tensor (float32)
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    )

    val_dataset = TensorDataset(
        torch.tensor(X_val, dtype=torch.float32),
        torch.tensor(y_val, dtype=torch.float32),
    )

    # DataLoader
    batch_size = 64

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    # 3. Compute Pos Weight to Handle Class Imbalance
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()

    if n_pos == 0:
        raise ValueError("No fall samples found in the training set.")

    pos_weight_val = n_neg / n_pos
    pos_weight = torch.tensor(
        [pos_weight_val],
        dtype=torch.float32,
    ).to(device)

    print(f"[INFO] Pos weight for Fall class: {pos_weight_val:.2f}")

    # 4. Initialize Model, Loss Function, Optimizer
    model = CNN1D_GRU_FallDetector().to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-4,
    )

    epochs = 30

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    # 5. Training Loop
    best_val_loss = float("inf")

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n--- STARTING MODEL TRAINING ---")

    for epoch in range(1, epochs + 1):
        # --- Training Phase ---
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)

            optimizer.zero_grad()

            logits = model(X_b)
            loss = criterion(logits, y_b)

            loss.backward()
            optimizer.step()

            # Loss calculation
            train_loss += loss.item() * X_b.size(0)

            # Accuracy calculation
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()

            train_correct += (preds == y_b).sum().item()
            train_total += y_b.size(0)

        train_loss /= len(train_loader.dataset)
        train_acc = train_correct / train_total

        # --- Validation Phase ---
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)

                logits = model(X_b)
                loss = criterion(logits, y_b)

                # Loss calculation
                val_loss += loss.item() * X_b.size(0)

                # Accuracy calculation
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()

                val_correct += (preds == y_b).sum().item()
                val_total += y_b.size(0)

        val_loss /= len(val_loader.dataset)
        val_acc = val_correct / val_total

        scheduler.step()

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} - Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} - Acc: {val_acc:.4f}"
        )

        # Save the best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH,
            )

            print(
                f"  --> Checkpoint saved to: {BEST_MODEL_PATH}"
            )

    print("\n[SUCCESS] Model Training Complete!")


if __name__ == "__main__":
    train_model()