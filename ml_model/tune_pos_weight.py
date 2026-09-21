"""
Grid search buat pos_weight di BCEWithLogitsLoss.

File ini TIDAK mengubah model.py, config.py, atau train_v1.py sama
sekali. Dia cuma melatih beberapa model dengan arsitektur original
kamu (unidirectional GRU + last-timestep, persis seperti
CNN1D_GRU_FallDetector yang sudah ada), masing-masing pakai
pengali pos_weight yang berbeda, lalu bandingin performanya di
VALIDATION set (bukan test set, biar test set tetap "bersih"
buat evaluasi akhir).

Cara pakai:
    python tune_pos_weight.py

Butuh v1_split.npz sudah ada di salah satu folder experiments/
(hasil dari split_v1.py / run_experiment.py sebelumnya).
"""

import copy
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from augment import AugmentedCSIDataset
from config import (
    EXPERIMENTS_DIR,
    DATA_SPLIT_SEED,
    MODEL_TRAIN_SEED,
    TRAINING_CONFIG,
    find_latest_experiment,
)
from model import CNN1D_GRU_FallDetector
from train_v1 import set_seed


# ============================================================
# GRID YANG DICOBA
# ============================================================
# Dikali ke pos_weight otomatis (n_neg / n_pos).
# Multiplier diperhalus dengan interval 0.05 untuk pencarian presisi.
POS_WEIGHT_MULTIPLIERS = [
    1.0,
    1.3,
    1.5,
]

# Berapa seed dilatih per kandidat. Ini kunci buat misahin efek
# asli dari pos_weight vs noise training (random init, urutan
# batch). Val set kamu kecil (55 sample fall), jadi 1 seed doang
# gampang menyesatkan, seperti yang kelihatan di hasil sebelumnya.
SEEDS_PER_CANDIDATE = [42, 12345, 2026]

# Berapa epoch per kandidat. Nggak perlu sebanyak training utama
# (30), karena ini cuma buat bandingin arah, bukan model final.
GRID_EPOCHS = 20


def load_split_data():
    """Ambil v1_split.npz dari eksperimen terbaru yang sudah ada."""
    experiment_dir = find_latest_experiment()
    split_path = experiment_dir / "v1_split.npz"

    if not split_path.exists():
        raise FileNotFoundError(
            f"{split_path} tidak ditemukan. "
            f"Jalankan split_v1.py atau run_experiment.py dulu."
        )

    data = np.load(split_path)
    print(f"[INFO] Pakai split dari: {experiment_dir.name}")

    return (
        data["X_train"],
        data["y_train"],
        data["X_val"],
        data["y_val"],
    )


def train_one_candidate(
    multiplier,
    seed,
    X_train,
    y_train,
    X_val,
    y_val,
    device,
):
    """Latih satu model dengan pos_weight = multiplier * rasio otomatis, dengan seed tertentu."""
    set_seed(seed)

    train_dataset = AugmentedCSIDataset(
        X_train,
        y_train,
        augment=TRAINING_CONFIG["augmentation"],
    )
    val_dataset = AugmentedCSIDataset(X_val, y_val, augment=False)

    batch_size = TRAINING_CONFIG["batch_size"]

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False
    )

    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    base_pos_weight = n_neg / n_pos
    pos_weight_val = base_pos_weight * multiplier

    pos_weight = torch.tensor(
        [pos_weight_val], dtype=torch.float32
    ).to(device)

    # Model arsitektur ORIGINAL, tidak diubah sama sekali
    model = CNN1D_GRU_FallDetector().to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=GRID_EPOCHS
    )

    threshold = TRAINING_CONFIG["classification_threshold"]

    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, GRID_EPOCHS + 1):
        model.train()
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_b), y_b)
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0.0
        all_probs, all_targets = [], []

        with torch.no_grad():
            for X_b, y_b in val_loader:
                X_b, y_b = X_b.to(device), y_b.to(device)
                logits = model(X_b)
                loss = criterion(logits, y_b)
                val_loss += loss.item() * X_b.size(0)

                probs = torch.sigmoid(logits)
                all_probs.extend(probs.cpu().numpy())
                all_targets.extend(y_b.cpu().numpy())

        val_loss /= len(val_loader.dataset)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    # Evaluasi checkpoint terbaik di val set
    model.load_state_dict(best_state)
    model.eval()

    all_probs, all_targets = [], []
    with torch.no_grad():
        for X_b, y_b in val_loader:
            X_b = X_b.to(device)
            probs = torch.sigmoid(model(X_b))
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(y_b.numpy())

    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    all_preds = (all_probs >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        all_targets, all_preds, labels=[0, 1]
    ).ravel()

    fnr = fn / (fn + tp) if (fn + tp) > 0 else float("nan")
    fall_recall = tp / (fn + tp) if (fn + tp) > 0 else float("nan")
    fall_f1 = f1_score(all_targets, all_preds, pos_label=1, zero_division=0)
    acc = (tn + tp) / (tn + fp + fn + tp)

    return {
        "multiplier": multiplier,
        "seed": seed,
        "pos_weight": round(pos_weight_val, 3),
        "best_val_loss": round(best_val_loss, 5),
        "val_accuracy": round(acc, 4),
        "val_fall_recall": round(fall_recall, 4),
        "val_fall_f1": round(fall_f1, 4),
        "val_fnr": round(fnr, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Device: {device}")

    X_train, y_train, X_val, y_val = load_split_data()

    print(f"[INFO] Grid pos_weight multiplier: {POS_WEIGHT_MULTIPLIERS}")
    print(f"[INFO] Seed per kandidat: {SEEDS_PER_CANDIDATE}")
    print(f"[INFO] Epoch per run: {GRID_EPOCHS}\n")

    all_runs = []       # tiap kombinasi multiplier x seed
    averaged_results = []  # rata-rata per multiplier

    for multiplier in POS_WEIGHT_MULTIPLIERS:
        print(f"=== Multiplier={multiplier} ===")
        runs_for_this_multiplier = []

        for seed in SEEDS_PER_CANDIDATE:
            result = train_one_candidate(
                multiplier, seed, X_train, y_train, X_val, y_val, device
            )
            all_runs.append(result)
            runs_for_this_multiplier.append(result)

            print(
                f"    seed={seed:<5} val_acc={result['val_accuracy']:.4f} | "
                f"fall_recall={result['val_fall_recall']:.4f} | "
                f"FNR={result['val_fnr']:.4f} | "
                f"FP={result['fp']} FN={result['fn']}"
            )

        # Rata-rata & std antar seed buat multiplier ini
        fnrs = [r["val_fnr"] for r in runs_for_this_multiplier]
        recalls = [r["val_fall_recall"] for r in runs_for_this_multiplier]
        accs = [r["val_accuracy"] for r in runs_for_this_multiplier]
        fps = [r["fp"] for r in runs_for_this_multiplier]
        fns = [r["fn"] for r in runs_for_this_multiplier]

        avg_result = {
            "multiplier": multiplier,
            "pos_weight": runs_for_this_multiplier[0]["pos_weight"],
            "mean_fnr": round(float(np.mean(fnrs)), 4),
            "std_fnr": round(float(np.std(fnrs)), 4),
            "mean_recall": round(float(np.mean(recalls)), 4),
            "mean_accuracy": round(float(np.mean(accs)), 4),
            "mean_fp": round(float(np.mean(fps)), 2),
            "mean_fn": round(float(np.mean(fns)), 2),
        }
        averaged_results.append(avg_result)

        print(
            f"    --> RATA-RATA: FNR={avg_result['mean_fnr']} "
            f"(std={avg_result['std_fnr']}), "
            f"recall={avg_result['mean_recall']}, "
            f"FP={avg_result['mean_fp']}, FN={avg_result['mean_fn']}\n"
        )

    # Simpan semua run mentah + ringkasan rata-rata
    raw_path = EXPERIMENTS_DIR / "pos_weight_grid_search_raw.csv"
    avg_path = EXPERIMENTS_DIR / "pos_weight_grid_search_avg.csv"

    with open(raw_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_runs[0].keys())
        writer.writeheader()
        writer.writerows(all_runs)

    with open(avg_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=averaged_results[0].keys())
        writer.writeheader()
        writer.writerows(averaged_results)

    print(f"[SUCCESS] Hasil mentah (tiap seed) disimpan ke: {raw_path}")
    print(f"[SUCCESS] Hasil rata-rata disimpan ke: {avg_path}")

    # Ringkasan diurutkan dari mean FNR terendah
    sorted_avg = sorted(averaged_results, key=lambda r: r["mean_fnr"])

    print("\n=== RINGKASAN RATA-RATA (diurutkan mean FNR terendah) ===")
    for r in sorted_avg:
        print(
            f"multiplier={r['multiplier']:<5} pos_weight={r['pos_weight']:<7} "
            f"mean_FNR={r['mean_fnr']:<7} (std={r['std_fnr']:<6}) "
            f"mean_recall={r['mean_recall']:<7} "
            f"mean_FP={r['mean_fp']:<5} mean_FN={r['mean_fn']}"
        )

    print(
        "\n[CATATAN] std_fnr yang besar artinya hasil multiplier itu "
        "belum stabil, jangan langsung dipilih walau mean-nya kelihatan "
        "bagus. Pilih kandidat dengan mean FNR rendah DAN std kecil "
        "(konsisten di berbagai seed), baru training model final "
        "pakai pos_weight itu dan verifikasi ke TEST SET lewat "
        "evaluate_v1.py."
    )


if __name__ == "__main__":
    main()