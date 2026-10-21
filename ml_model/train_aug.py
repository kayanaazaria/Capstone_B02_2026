"""Augmentation-enabled training track.

A standalone copy of train_v1.py that writes to its own experiments_ml/ folder
(never the shared experiments/) and enables per-batch, label-preserving training
augmentation. The baseline train_v1.py and its experiments/ output are left
untouched. Dataset source follows the shared config.DATA_PATH.

Run from the repository root:  python ml_model/train_aug.py
"""

from datetime import datetime
import csv
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    DATA_PATH,
    TRAINING_SEED,
    TRAINING_CONFIG_ML,
    create_base_config_ml,
    create_experiment_dir_ml,
    save_config,
)
from augment import augment_batch
from model import CNN1D_GRU_FallDetector


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_model(experiment_dir=None, training_seed=None, split_path=None):
    # 1. Create or use experiment directory (_ml track)
    if experiment_dir is None:
        experiment_dir = create_experiment_dir_ml()

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_model_path = (experiment_dir / "best_model.pt")
    config_path = (experiment_dir / "config.json")
    training_log_path = (experiment_dir / "training_log.csv")

    # 2. Reproducibility
    if training_seed is None:
        training_seed = TRAINING_SEED
    set_seed(training_seed)

    # 3. Create Experiment Configuration (_ml track: augmentation enabled)
    config = create_base_config_ml(experiment_dir)
    config["training"]["random_seed"] = training_seed
    save_config(config, experiment_dir)

    # 4. Device Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Experiment: {experiment_dir.name}")
    print(f"[INFO] Experiment directory: {experiment_dir.resolve()}")

    # 5. Load Split Data
    if split_path is None:
        split_path = experiment_dir / "v1_split.npz"
    config["data"]["split_source"] = str(split_path.resolve())
    save_config(config, experiment_dir)

    if not split_path.exists():
        raise FileNotFoundError(
            f"File {split_path} not found. "
            f"Run split_v1.py first."
        )

    data = np.load(split_path)

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    print(f"[INFO] Training data shape: {X_train.shape}")
    print(f"[INFO] Validation data shape: {X_val.shape}")

    # 6. Convert to PyTorch Tensor
    train_dataset = TensorDataset(
        torch.tensor(
            X_train,
            dtype=torch.float32,
        ),
        torch.tensor(
            y_train,
            dtype=torch.float32,
        ),
    )

    val_dataset = TensorDataset(
        torch.tensor(
            X_val,
            dtype=torch.float32,
        ),
        torch.tensor(
            y_val,
            dtype=torch.float32,
        ),
    )

    batch_size = TRAINING_CONFIG_ML["batch_size"]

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

    # 7. Compute Pos Weight to Handle Class Imbalance
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()

    if n_pos == 0:
        raise ValueError("No fall samples found in the training set.")

    # pos_weight: pakai override dari config bila diset (angka), selain itu
    # jatuh ke rasio otomatis n_neg/n_pos (perilaku lama).
    override = TRAINING_CONFIG_ML.get("pos_weight_override")
    if override is not None:
        pos_weight_val = float(override)
        print(f"[INFO] Pos weight OVERRIDE dari config: {pos_weight_val:.2f} "
              f"(otomatis n_neg/n_pos = {n_neg / n_pos:.2f})")
    else:
        pos_weight_val = (n_neg / n_pos)
        print(f"[INFO] Pos weight for Fall class: {pos_weight_val:.2f}")

    pos_weight = torch.tensor(
        [pos_weight_val],
        dtype=torch.float32,
    ).to(device)

    config["training"]["pos_weight"] = (float(pos_weight_val))
    save_config(config, experiment_dir)

    # 8. Initialize Model, Loss, Optimizer
    model = CNN1D_GRU_FallDetector().to(device)

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAINING_CONFIG_ML[
            "learning_rate"
        ],
        weight_decay=TRAINING_CONFIG_ML[
            "weight_decay"
        ],
    )

    epochs = TRAINING_CONFIG_ML["epochs"]

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
        )
    )

    threshold = TRAINING_CONFIG_ML["classification_threshold"]

    # Training-only augmentation config (applied per batch during model.train()).
    aug_config = TRAINING_CONFIG_ML.get("augmentation")
    aug_enabled = bool(aug_config and aug_config.get("enabled", False))
    if aug_enabled:
        print(f"[INFO] Training augmentation ENABLED: {aug_config}")
    else:
        print("[INFO] Training augmentation disabled")

    # 9. Prepare Training Log
    with open(
        training_log_path,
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

    # 10. Training Loop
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
            X_b = X_b.to(device)
            y_b = y_b.to(device)

            # Augment the training batch only (never validation). Labels are
            # preserved. No-op when augmentation is disabled.
            if aug_enabled:
                X_b = augment_batch(X_b, aug_config)

            optimizer.zero_grad()

            logits = model(X_b)

            loss = criterion(
                logits,
                y_b,
            )

            loss.backward()
            optimizer.step()

            train_loss += (
                loss.item() * X_b.size(0)
            )

            probs = torch.sigmoid(logits)

            preds = (
                (probs >= threshold)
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
                X_b = X_b.to(device)
                y_b = y_b.to(device)

                logits = model(X_b)

                loss = criterion(
                    logits,
                    y_b,
                )

                val_loss += (
                    loss.item()
                    * X_b.size(0)
                )

                probs = torch.sigmoid(logits)

                preds = (
                    (probs >= threshold)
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
            f"Train Loss: {train_loss:.4f} - Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} - Val Acc: {val_acc:.4f}"
        )

        # Save training log
        with open(
            training_log_path,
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
                best_model_path,
            )

            print(f"  --> Checkpoint saved to: {best_model_path}")
            config["results"]["best_epoch"] = best_epoch
            config["results"]["best_val_loss"] = float(best_val_loss)
            save_config(config, experiment_dir)

    print("\n[SUCCESS] Model Training Complete!")
    print(f"[INFO] Best epoch: {best_epoch}")
    print(f"[INFO] Best validation loss: {best_val_loss:.6f}")
    print(f"[INFO] Training log saved to: {training_log_path.resolve()}")

    return experiment_dir

if __name__ == "__main__":
    train_model()
