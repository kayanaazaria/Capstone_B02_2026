from pathlib import Path
from datetime import datetime
import csv
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import CNN1D_GRU_FallDetector

import random

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DATA_PATH = Path("../preprocessing/processed/v1/shared_filtered/v1_split.npz")

EXPERIMENT_NAME = "v1_baseline_20260916_2344"
EXPERIMENT_DIR = Path("experiments") / EXPERIMENT_NAME

BEST_MODEL_PATH = EXPERIMENT_DIR / "best_model.pt"
CONFIG_PATH = EXPERIMENT_DIR / "config.json"
TRAINING_LOG_PATH = EXPERIMENT_DIR / "training_log.csv"


def create_config():
    config = {
        "experiment_name": EXPERIMENT_NAME,
        "created_at": datetime.now().isoformat(timespec="seconds"),

        "data": {
            "source": str(DATA_PATH),
            "input_shape": [150, 56],
            "num_channels": 56,
            "num_timesteps": 150,
            "binary_classification": True,
            "label_rule": "fall_* -> 1, everything else -> 0",
        },

        "preprocessing": {
            "version": "v1",
            "target_fs_hz": 100,
            "dc_ema_tau_sec": 3.0,
            "butterworth_order": 4,
            "butterworth_cutoff_hz": 20.0,
            "window_sec": 1.5,
            "stride_sec": 0.25,
            "target_samples": 150,
            "quality_gate": {
                "max_duration_sec": 6.0,
                "min_real_samples_per_sec": 30,
            },
            "active_phase_detection": False,
            "pca": False,
        },

        "representation": {
            "type": "filtered_csi",
            "pca_components": None,
        },

        "normalization": {
            "type": "StandardScaler",
            "fit_on": "training_set_only",
            "per_channel": True,
        },

        "model": {
            "type": "CNN1D_GRU",
            "in_channels": 56,
            "conv_channels": [64, 128],
            "kernel_sizes": [5, 3],
            "pooling": [2, 2],
            "gru_hidden_size": 64,
            "gru_num_layers": 1,
            "bidirectional": False,
            "dropout_rate": 0.3,
        },

        "training": {
            "batch_size": 64,
            "epochs": 30,
            "optimizer": "AdamW",
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "loss": "BCEWithLogitsLoss",
            "pos_weight": None,
            "scheduler": "CosineAnnealingLR",
            "augmentation": False,
            "random_state": 42,
            "classification_threshold": 0.5,
        },

        "results": {
            "best_epoch": None,
            "best_val_loss": None,
        },
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    return config


def update_config(config, pos_weight_val, best_epoch, best_val_loss):
    config["training"]["pos_weight"] = float(pos_weight_val)
    config["results"]["best_epoch"] = int(best_epoch)
    config["results"]["best_val_loss"] = float(best_val_loss)

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)


def train_model():
    # 1. Create experiment directory
    EXPERIMENT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = create_config()

    # 2. Device Configuration
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Experiment: {EXPERIMENT_NAME}")
    print(f"[INFO] Experiment directory: {EXPERIMENT_DIR.resolve()}")

    # 3. Load Split Data
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"File {DATA_PATH} not found. Run split_v1.py first."
        )

    data = np.load(DATA_PATH)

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

    # 4. Compute Pos Weight to Handle Class Imbalance
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()

    if n_pos == 0:
        raise ValueError("No fall samples found in the training set.")

    pos_weight_val = n_neg / n_pos

    pos_weight = torch.tensor(
        [pos_weight_val],
        dtype=torch.float32,
    ).to(device)

    print(
        f"[INFO] Pos weight for Fall class: "
        f"{pos_weight_val:.2f}"
    )

    # Save actual pos_weight used
    config["training"]["pos_weight"] = float(pos_weight_val)

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    # 5. Initialize Model, Loss Function, Optimizer
    model = CNN1D_GRU_FallDetector().to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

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

    # 6. Prepare Training Log
    with open(
        TRAINING_LOG_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "learning_rate",
            ]
        )

    # 7. Training Loop
    best_val_loss = float("inf")
    best_epoch = None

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

            loss = criterion(
                logits,
                y_b,
            )

            loss.backward()
            optimizer.step()

            # Loss calculation
            train_loss += (
                loss.item() * X_b.size(0)
            )

            # Accuracy calculation
            probs = torch.sigmoid(logits)

            preds = (
                (probs >= 0.5)
                .float()
            )

            train_correct += (
                (preds == y_b)
                .sum()
                .item()
            )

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

                loss = criterion(
                    logits,
                    y_b,
                )

                # Loss calculation
                val_loss += (
                    loss.item() * X_b.size(0)
                )

                # Accuracy calculation
                probs = torch.sigmoid(logits)

                preds = (
                    (probs >= 0.5)
                    .float()
                )

                val_correct += (
                    (preds == y_b)
                    .sum()
                    .item()
                )

                val_total += y_b.size(0)

        val_loss /= len(val_loader.dataset)
        val_acc = val_correct / val_total

        scheduler.step()

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} - Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} - Acc: {val_acc:.4f}"
        )

        # Save training log
        with open(
            TRAINING_LOG_PATH,
            "a",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.writer(f)

            writer.writerow(
                [
                    epoch,
                    f"{train_loss:.6f}",
                    f"{train_acc:.6f}",
                    f"{val_loss:.6f}",
                    f"{val_acc:.6f}",
                    f"{current_lr:.10f}",
                ]
            )

        # Save the best checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch

            torch.save(
                model.state_dict(),
                BEST_MODEL_PATH,
            )

            print(
                f"  --> Checkpoint saved to: "
                f"{BEST_MODEL_PATH}"
            )

            update_config(
                config,
                pos_weight_val,
                best_epoch,
                best_val_loss,
            )

    print("\n[SUCCESS] Model Training Complete!")
    print(f"[INFO] Best epoch: {best_epoch}")
    print(f"[INFO] Best validation loss: {best_val_loss:.6f}")
    print(
        f"[INFO] Training log saved to: "
        f"{TRAINING_LOG_PATH.resolve()}"
    )


if __name__ == "__main__":
    train_model()