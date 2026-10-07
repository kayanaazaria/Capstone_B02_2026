import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import numpy as np

from config import (
    EXPERIMENTS_DIR,
    EXPERIMENT_PREFIX,
    MODEL_NAME,
    get_experiment_model_name,
)
from models import MODEL_NAMES


def check_model_stability(model_name=MODEL_NAME):
    recalls = []
    non_fall_recalls = []
    fnrs = []
    accuracies = []
    rows_data = []

    # Counter untuk augmentasi di JSON summary
    aug_on_count = 0
    aug_off_count = 0

    experiment_folders = [
        d
        for d in sorted(EXPERIMENTS_DIR.glob(f"{EXPERIMENT_PREFIX}_*"))
        if d.is_dir() and get_experiment_model_name(d) == model_name
    ]

    if not any((d / "evaluation.json").exists() for d in experiment_folders):
        print(
            f"[INFO] Tidak ada eksperimen dengan evaluation.json untuk model "
            f"'{model_name}'. Jalankan run_experiment.py --model {model_name} dulu."
        )
        return

    # Folder tujuan: experiments/stability/stability_run_<model>_<timestamp>
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        EXPERIMENTS_DIR / "stability" / f"stability_run_{model_name}_{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Model: {model_name}")
    print(
        f"{'EXPERIMENT NAME':<45} | {'SEED':<6} | {'AUGMENT':<7} | {'ACCURACY':<9} | {'FALL REC':<9} | {'NON-FALL REC':<12} | {'FNR':<7} | {'FN':<3} | {'FP':<3}"
    )
    print("-" * 135)

    for exp_dir in experiment_folders:
        eval_file = exp_dir / "evaluation.json"
        config_file = exp_dir / "config.json"

        if not eval_file.exists():
            continue

        with open(eval_file, "r") as f:
            data = json.load(f)

        train_seed = "N/A"
        augmentation_status = "OFF"

        if config_file.exists():
            with open(config_file, "r") as cf:
                config_data = json.load(cf)

                # Ambil Seed
                train_seed = config_data.get("training", {}).get(
                    "random_seed", "N/A"
                )

                # Cek settingan augmentasi dari TRAINING_CONFIG / config.json
                aug_val = config_data.get("training", {}).get(
                    "augmentation", False
                )
                if isinstance(aug_val, bool):
                    augmentation_status = "ON" if aug_val else "OFF"
                elif isinstance(aug_val, dict):
                    augmentation_status = (
                        "ON" if aug_val.get("enabled", True) else "OFF"
                    )

        # Hitung statistik Augmentasi
        if augmentation_status == "ON":
            aug_on_count += 1
        else:
            aug_off_count += 1

        acc = data["metrics"]["accuracy"]
        fall_recall = data["metrics"]["fall_recall"]

        tn = data["confusion_matrix"]["true_negative"]
        fp = data["confusion_matrix"]["false_positive"]
        fn = data["confusion_matrix"]["false_negative"]
        tp = data["confusion_matrix"]["true_positive"]

        non_fall_recall = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0

        recalls.append(fall_recall)
        non_fall_recalls.append(non_fall_recall)
        fnrs.append(fnr)
        accuracies.append(acc)

        row_dict = {
            "experiment_name": exp_dir.name,
            "model_name": model_name,
            "seed": train_seed,
            "augmentation": augmentation_status,
            "accuracy": round(acc, 4),
            "fall_recall": round(fall_recall, 4),
            "non_fall_recall": round(non_fall_recall, 4),
            "fnr": round(fnr, 4),
            "fn": int(fn),
            "fp": int(fp),
            "tn": int(tn),
            "tp": int(tp),
        }
        rows_data.append(row_dict)

        print(
            f"{exp_dir.name:<45} | {str(train_seed):<6} | {augmentation_status:<7} | {acc*100:6.2f}%   | {fall_recall*100:7.2f}%  | {non_fall_recall*100:10.2f}%    | {fnr*100:5.2f}% | {fn:<3} | {fp:<3}"
        )

    print("-" * 135)
    print(
        f"RATA-RATA ACCURACY      : {np.mean(accuracies)*100:.2f}% (Std: {np.std(accuracies)*100:.2f}%)"
    )
    print(
        f"RATA-RATA FALL RECALL   : {np.mean(recalls)*100:.2f}% (Min: {np.min(recalls)*100:.2f}%)"
    )
    print(
        f"RATA-RATA NON-FALL REC  : {np.mean(non_fall_recalls)*100:.2f}% (Min: {np.min(non_fall_recalls)*100:.2f}%)"
    )
    print(
        f"RATA-RATA FNR           : {np.mean(fnrs)*100:.2f}% (Max: {np.max(fnrs)*100:.2f}%)"
    )

    status_fall_recall = (
        "[LULUS] Terburuk pun Fall Recall tetap di atas 70%!"
        if np.min(recalls) >= 0.70
        else "[PERINGATAN] Ada run dengan Fall Recall di bawah 70%."
    )
    status_fnr = (
        "[LULUS] Terburuk pun FNR tetap di bawah 15%!"
        if np.max(fnrs) <= 0.15
        else "[PERINGATAN] Ada run dengan FNR melampaui 15%."
    )

    print("\n--- STATUS KRITERIA KESELAMATAN ---")
    print(status_fall_recall)
    print(status_fnr)

    # File Output
    csv_file_path = output_dir / "stability_report.csv"
    summary_json_path = output_dir / "stability_summary.json"

    if rows_data:
        fieldnames = list(rows_data[0].keys())
        with open(csv_file_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows_data)

    # Struktur JSON ringkasan (Lengkap dengan data Augmentasi)
    summary_data = {
        "run_timestamp": timestamp,
        "model_name": model_name,
        "total_experiments": len(rows_data),
        "augmentation_summary": {
            "on_count": aug_on_count,
            "off_count": aug_off_count,
        },
        "metrics_summary": {
            "mean_accuracy": round(float(np.mean(accuracies)), 4),
            "std_accuracy": round(float(np.std(accuracies)), 4),
            "mean_fall_recall": round(float(np.mean(recalls)), 4),
            "min_fall_recall": round(float(np.min(recalls)), 4),
            "mean_non_fall_recall": round(float(np.mean(non_fall_recalls)), 4),
            "min_non_fall_recall": round(float(np.min(non_fall_recalls)), 4),
            "mean_fnr": round(float(np.mean(fnrs)), 4),
            "max_fnr": round(float(np.max(fnrs)), 4),
        },
        "safety_checks": {
            "status_fall_recall": status_fall_recall,
            "status_fnr": status_fnr,
        },
    }

    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=4)

    print(
        f"\n[SUCCESS] Folder evaluasi dibuat    : experiments/stability/{output_dir.name}"
    )
    print(f"[SUCCESS] Laporan CSV disimpan ke  : {csv_file_path}")
    print(f"[SUCCESS] Laporan JSON disimpan ke : {summary_json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default=MODEL_NAME,
        help=f"Model whose experiments are summarized (default: {MODEL_NAME})",
    )
    args = parser.parse_args()

    check_model_stability(model_name=args.model)