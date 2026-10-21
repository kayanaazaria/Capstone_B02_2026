"""Train the pure 1D-CNN (no GRU) multi-seed on the all_rooms split.

Companion to run_multi_seed.py but for CNN1D_FallDetector (model_cnn.py). Same
data, same per-trial split (SPLIT_SEED), same pos_weight override and no
augmentation, so the CNN-only model is directly comparable to the CNN-GRU. Each
seed writes seed_<n>/best_model.pt + config.json + validation.json under a
multi_seed_cnn_... folder in experiments_cnn/, matching the layout export_cnn.py
and the continuous evaluation expect.

Run from repo root:  python ml_model/train_cnn.py
"""

import copy
import csv
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from config import (
    DATA_PATH, EXPERIMENTS_CNN_DIR, EXPERIMENT_CNN_PREFIX,
    MULTI_SEED_TRAINING_SEEDS, SPLIT_SEED, TRAINING_CONFIG_ML,
    MODEL_CONFIG, PREPROCESSING_CONFIG,
)
from model_cnn import CNN1D_FallDetector
from split_v1 import prepare_and_split_data
from cross_validate import binary_metrics, loader, predict
from augment import augment_batch


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train_one(seed, seed_dir, split_path, device, aug_enabled=False):
    set_seed(seed)
    seed_dir.mkdir(parents=True, exist_ok=True)
    data = np.load(split_path)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    batch = TRAINING_CONFIG_ML["batch_size"]
    epochs = TRAINING_CONFIG_ML["epochs"]
    lr = TRAINING_CONFIG_ML["learning_rate"]
    wd = TRAINING_CONFIG_ML["weight_decay"]
    thr = TRAINING_CONFIG_ML["classification_threshold"]

    tl = DataLoader(TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                                  torch.tensor(y_train, dtype=torch.float32)),
                    batch_size=batch, shuffle=True)
    vl = DataLoader(TensorDataset(torch.tensor(X_val, dtype=torch.float32),
                                  torch.tensor(y_val, dtype=torch.float32)),
                    batch_size=batch, shuffle=False)

    n_pos = int((y_train == 1).sum()); n_neg = int((y_train == 0).sum())
    override = TRAINING_CONFIG_ML.get("pos_weight_override")
    pw = float(override) if override is not None else n_neg / max(n_pos, 1)
    print(f"[INFO] seed {seed}: pos_weight={pw:.2f} (auto {n_neg/max(n_pos,1):.2f})")

    model = CNN1D_FallDetector().to(device)
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    # Training augmentation (per batch, label-preserving) only when requested.
    # Uses the same config block as the CNN-GRU aug track; we force enabled here.
    aug_config = dict(TRAINING_CONFIG_ML.get("augmentation") or {})
    if aug_enabled:
        aug_config["enabled"] = True
        print(f"[INFO] seed {seed}: training augmentation ENABLED")
    else:
        aug_config["enabled"] = False

    best_loss, best_state, best_ep = float("inf"), None, 0
    log = seed_dir / "training_log.csv"
    with log.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["epoch", "train_loss", "val_loss"])
        for ep in range(1, epochs + 1):
            model.train(); tr = 0.0
            for xb, yb in tl:
                xb, yb = xb.to(device), yb.to(device)
                if aug_config["enabled"]:
                    xb = augment_batch(xb, aug_config)
                opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
                tr += loss.item() * len(yb)
            model.eval(); vloss = 0.0
            with torch.no_grad():
                for xb, yb in vl:
                    yb = yb.to(device)
                    vloss += crit(model(xb.to(device)), yb).item() * len(yb)
            tr /= len(y_train); vloss /= len(y_val); sch.step()
            w.writerow([ep, tr, vloss])
            if vloss < best_loss:
                best_loss, best_ep = vloss, ep
                best_state = copy.deepcopy(model.state_dict())
                torch.save(best_state, seed_dir / "best_model.pt")
            print(f"  seed={seed} ep={ep:02d}/{epochs} train={tr:.4f} val={vloss:.4f}", flush=True)

    model.load_state_dict(best_state)
    config = {
        "data": {"source": str(DATA_PATH),
                 "label_rule": "manual fall interval: overlap >= 0.5s -> 1; zero overlap -> 0; partial overlap below 0.5s -> ambiguous/excluded"},
        "model": {**MODEL_CONFIG, "type": "CNN1D_no_gru"},
        "preprocessing": PREPROCESSING_CONFIG,
        "training": {"random_seed": seed, "pos_weight": pw, "epochs": epochs,
                     "batch_size": batch, "learning_rate": lr, "weight_decay": wd,
                     "classification_threshold": thr},
        "results": {"best_epoch": best_ep, "best_val_loss": best_loss},
    }
    (seed_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    prob, targ = predict(model, vl, device)
    metrics = binary_metrics(targ, prob, thr)
    (seed_dir / "validation.json").write_text(
        json.dumps({"seed": seed, "best_epoch": best_ep, "best_val_loss": best_loss,
                    "validation_metrics": metrics}, indent=2), encoding="utf-8")
    print(f"[VAL] seed={seed} F1={metrics['fall_f1']:.3f} recall={metrics['fall_recall']:.3f} "
          f"FP={metrics['false_positive']} FN={metrics['false_negative']}", flush=True)
    return metrics


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aug", action="store_true",
                    help="Enable per-batch training augmentation (default off)")
    args = ap.parse_args()

    seeds = list(MULTI_SEED_TRAINING_SEEDS)
    EXPERIMENTS_CNN_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = "aug" if args.aug else "noaug"
    exp = EXPERIMENTS_CNN_DIR / f"multi_seed_{EXPERIMENT_CNN_PREFIX}_{tag}_{ts}"
    exp.mkdir()
    split_path = exp / "v1_split.npz"
    print(f"[INFO] CNN-only (no GRU), augmentation={'ON' if args.aug else 'OFF'}. "
          f"Split seed {SPLIT_SEED}; seeds {seeds}")
    print(f"[INFO] Output: {exp.resolve()}")
    prepare_and_split_data(experiment_dir=exp)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = []
    for seed in seeds:
        m = train_one(seed, exp / f"seed_{seed}", split_path, device, aug_enabled=args.aug)
        runs.append({"seed": seed, "validation_metrics": m})

    summary = {"data_source": str(DATA_PATH), "split_seed": SPLIT_SEED,
               "training_seeds": seeds, "model": "CNN1D_no_gru",
               "augmentation": args.aug,
               "pos_weight_override": TRAINING_CONFIG_ML.get("pos_weight_override"),
               "runs": runs}
    (exp / "multi_seed_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SUCCESS] Summary saved to: {(exp / 'multi_seed_summary.json').resolve()}")


if __name__ == "__main__":
    main()
