import argparse
import csv
from datetime import datetime
import json
import random

from augment import AugmentedCSIDataset
from pathlib import Path

from config import (
    DATA_PATH,
    MODEL_NAME,
    MODEL_TRAIN_SEED,
    TRAINING_CONFIG,
    create_base_config,
    create_experiment_dir,
    resolve_model_name,
    save_config,
)
from models import MODEL_NAMES, count_parameters, get_model
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler  # <-- Pastikan ada kata 'import' di sini


def set_seed(seed):
    """Set random seed for reproducibility.

    If seed is None, skip setting fixed seed for natural randomness.
    """
    if seed is None:
        print(
            "[INFO] MODEL_TRAIN_SEED is None. Running with natural randomness."
        )
        return

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_balanced_sampler(y, fall_oversample_factor=1.0):
    """
    Buat WeightedRandomSampler yang mengoversampling window fall.

    num_samples sengaja dijaga sama dengan len(y) (bukan diperbesar),
    supaya window non-fall tidak kehilangan eksposur secara drastis
    dalam satu epoch. fall_oversample_factor=1.0 berarti sampling
    proporsional seperti biasa (tidak ada oversampling).
    """
    y = np.asarray(y)
    n_fall = int((y == 1).sum())
    n_non_fall = int((y == 0).sum())

    weight_fall = fall_oversample_factor / n_fall
    weight_non_fall = 1.0 / n_non_fall

    sample_weights = np.where(y == 1, weight_fall, weight_non_fall)
    sample_weights = torch.as_tensor(sample_weights, dtype=torch.double)

    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(y),
        replacement=True,
    )


def train_model(experiment_dir=None, model_name=None, epochs=None, seed=None):
    model_name = resolve_model_name(model_name)

    # 1. Create or use experiment directory
    if experiment_dir is None:
        experiment_dir = create_experiment_dir(model_name=model_name)

    experiment_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    best_model_path = experiment_dir / "best_model.pt"
    config_path = experiment_dir / "config.json"
    training_log_path = experiment_dir / "training_log.csv"

    # 2. Reproducibility
    current_train_seed = seed if seed is not None else MODEL_TRAIN_SEED
    if current_train_seed is None:
        current_train_seed = random.randint(1, 100000)

    set_seed(current_train_seed)
    print(f"[INFO] Model dilatih menggunakan TRAINING SEED nomor: {current_train_seed}")

    # 3. Create Experiment Configuration
    epochs = epochs if epochs is not None else TRAINING_CONFIG["epochs"]

    config = create_base_config(experiment_dir, model_name=model_name)
    config["training"]["random_seed"] = current_train_seed
    config["training"]["epochs"] = epochs
    save_config(config, experiment_dir)

    # 4. Device Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Experiment: {experiment_dir.name}")
    print(f"[INFO] Experiment directory: {experiment_dir.resolve()}")

    # 5. Load Split Data
    split_path = experiment_dir / "v1_split.npz"

    if not split_path.exists():
        raise FileNotFoundError(
            f"File {split_path} not found. " f"Run split_v1.py first."
        )

    data = np.load(split_path)

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    print(f"[INFO] Training data shape: {X_train.shape}")
    print(f"[INFO] Validation data shape: {X_val.shape}")

    # 6. Convert to PyTorch Dataset
    augment_flag = TRAINING_CONFIG["augmentation"]

    print(f"[INFO] Data augmentation: {'ON' if augment_flag else 'OFF'}")

    train_dataset = AugmentedCSIDataset(
        X_train,
        y_train,
        augment=augment_flag,
    )

    val_dataset = AugmentedCSIDataset(
        X_val,
        y_val,
        augment=False,
    )

    batch_size = TRAINING_CONFIG["batch_size"]

    # Oversampling window fall (netral kalau fall_oversample_factor == 1.0,
    # supaya tidak menumpuk dengan pos_weight_multiplier secara default)
    fall_oversample_factor = TRAINING_CONFIG.get("fall_oversample_factor", 1.0)

    if fall_oversample_factor != 1.0:
        sampler = make_balanced_sampler(y_train, fall_oversample_factor)
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,  # tidak boleh dipakai bareng shuffle=True
        )
        print(f"[INFO] Fall oversample factor: {fall_oversample_factor} (sampler aktif)")
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
        )
        print("[INFO] Fall oversample factor: 1.0 (sampler tidak aktif, pakai shuffle biasa)")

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

    # Ambil multiplier dari TRAINING_CONFIG
    multiplier = TRAINING_CONFIG.get("pos_weight_multiplier", 1.0)
    base_pos_weight = n_neg / n_pos
    pos_weight_val = base_pos_weight * multiplier

    pos_weight = torch.tensor(
        [pos_weight_val],
        dtype=torch.float32,
    ).to(device)

    print(f"[INFO] Base Pos Weight (n_neg/n_pos): {base_pos_weight:.2f}")
    print(f"[INFO] Multiplier: {multiplier}")
    print(f"[INFO] Final Pos Weight used: {pos_weight_val:.2f}")

    # Simpan multiplier, pos_weight, dan fall_oversample_factor ke config snapshot
    config["training"]["pos_weight_multiplier"] = float(multiplier)
    config["training"]["pos_weight"] = float(round(pos_weight_val, 4))
    config["training"]["fall_oversample_factor"] = float(fall_oversample_factor)
    save_config(config, experiment_dir)

    # 8. Initialize Model, Loss, Optimizer
    model = get_model(model_name, model_config=config["model"]).to(device)

    num_parameters = count_parameters(model)
    print(f"[INFO] Model: {model_name} ({type(model).__name__})")
    print(f"[INFO] Trainable parameters: {num_parameters:,}")
    config["results"]["num_parameters"] = int(num_parameters)
    save_config(config, experiment_dir)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
    )

    threshold = TRAINING_CONFIG["classification_threshold"]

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

            optimizer.zero_grad()

            logits = model(X_b)

            loss = criterion(
                logits,
                y_b,
            )

            loss.backward()
            optimizer.step()

            train_loss += loss.item() * X_b.size(0)

            probs = torch.sigmoid(logits)

            preds = (probs >= threshold).float()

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
                X_b = X_b.to(device)
                y_b = y_b.to(device)

                logits = model(X_b)

                loss = criterion(
                    logits,
                    y_b,
                )

                val_loss += loss.item() * X_b.size(0)

                probs = torch.sigmoid(logits)

                preds = (probs >= threshold).float()

                val_correct += (preds == y_b).sum().item()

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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Aktifkan augmentasi data saat training",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default=MODEL_NAME,
        help=f"Model architecture (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override TRAINING_CONFIG['epochs']",
    )
    parser.add_argument(
        "--experiment-dir",
        default=None,
        help="Existing experiment dir that already contains v1_split.npz",
    )
    args = parser.parse_args()

    TRAINING_CONFIG["augmentation"] = args.augment

    train_model(
        experiment_dir=Path(args.experiment_dir) if args.experiment_dir else None,
        model_name=args.model,
        epochs=args.epochs,
    )