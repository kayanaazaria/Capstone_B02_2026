"""Train and evaluate several model architectures on the SAME split.

Run from the ml_model folder:

    python compare_models.py                                  # all models
    python compare_models.py --models 1dcnn_gru,1dcnn_bigru,tcn
    python compare_models.py --quick                          # 2-epoch smoke test
    python compare_models.py --seeds 42,12345,2026            # repeat per seed

Output: experiments/model_comparison/<timestamp>/
    comparison_config.json, _split/, one run dir per model x seed,
    summary.csv (one row per run), summary_by_model.csv (mean/std per model)
"""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

from config import (
    EXPERIMENTS_DIR,
    MODEL_TRAIN_SEED,
    TRAINING_CONFIG,
    create_experiment_dir,
)
from evaluate_v1 import evaluate_model
from models import MODEL_NAMES
from split_v1 import prepare_and_split_data
from train_v1 import train_model

QUICK_EPOCHS = 2

SUMMARY_COLUMNS = [
    "model_name", "seed", "status", "num_parameters", "epochs",
    "best_epoch", "best_val_loss", "accuracy", "macro_f1",
    "fall_precision", "fall_recall", "fall_f1",
    "non_fall_precision", "non_fall_recall", "non_fall_f1",
    "fnr", "tn", "fp", "fn", "tp", "train_time_sec", "experiment_dir",
]

AGG_METRICS = [
    "accuracy", "macro_f1", "fall_recall", "fall_precision",
    "fall_f1", "non_fall_recall", "fnr",
]

SPLIT_FILES = ["v1_split.npz", "v1_scaler.joblib"]


def parse_models(value):
    names = [m.strip() for m in value.split(",") if m.strip()]
    unknown = [m for m in names if m not in MODEL_NAMES]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"Unknown model(s): {', '.join(unknown)}. "
            f"Available: {', '.join(MODEL_NAMES)}"
        )
    if not names:
        raise argparse.ArgumentTypeError("--models is empty")
    return names


def parse_seeds(value):
    try:
        return [int(s.strip()) for s in value.split(",") if s.strip()]
    except ValueError as e:
        raise argparse.ArgumentTypeError(f"Invalid --seeds: {e}")


def create_comparison_dir():
    root = EXPERIMENTS_DIR / "model_comparison"
    root.mkdir(parents=True, exist_ok=True)

    base = datetime.now().strftime("%Y%m%d_%H%M%S")
    comparison_dir = root / base
    counter = 1
    while comparison_dir.exists():
        comparison_dir = root / f"{base}_{counter:02d}"
        counter += 1

    comparison_dir.mkdir(parents=True, exist_ok=False)
    return comparison_dir


def link_split_files(split_dir, exp_dir):
    """Hard-link the shared split into a run dir (copy if linking fails)."""
    for fname in SPLIT_FILES:
        src, dst = split_dir / fname, exp_dir / fname
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)


def build_row(model_name, seed, exp_dir, evaluation, train_time):
    with open(exp_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    m = evaluation["metrics"]
    cm = evaluation["confusion_matrix"]

    return {
        "model_name": model_name,
        "seed": seed,
        "status": "ok",
        "num_parameters": evaluation.get("num_parameters"),
        "epochs": config["training"]["epochs"],
        "best_epoch": config["results"]["best_epoch"],
        "best_val_loss": config["results"]["best_val_loss"],
        "accuracy": m["accuracy"],
        "macro_f1": m["macro_f1"],
        "fall_precision": m["fall_precision"],
        "fall_recall": m["fall_recall"],
        "fall_f1": m["fall_f1"],
        "non_fall_precision": m["non_fall_precision"],
        "non_fall_recall": m["non_fall_recall"],
        "non_fall_f1": m["non_fall_f1"],
        "fnr": m["fnr"],
        "tn": cm["true_negative"],
        "fp": cm["false_positive"],
        "fn": cm["false_negative"],
        "tp": cm["true_positive"],
        "train_time_sec": round(train_time, 2),
        "experiment_dir": str(exp_dir),
    }


def aggregate(rows, model_names):
    agg_rows = []
    for name in model_names:
        ok = [r for r in rows if r["model_name"] == name and r["status"] == "ok"]
        row = {
            "model_name": name,
            "runs_ok": len(ok),
            "runs_total": sum(1 for r in rows if r["model_name"] == name),
            "num_parameters": ok[0]["num_parameters"] if ok else None,
        }
        for metric in AGG_METRICS:
            values = [float(r[metric]) for r in ok]
            row[f"{metric}_mean"] = round(float(np.mean(values)), 4) if values else None
            row[f"{metric}_std"] = round(float(np.std(values)), 4) if values else None
        agg_rows.append(row)

    def sort_key(r):
        return (
            r["fall_f1_mean"] if r["fall_f1_mean"] is not None else -1.0,
            r["macro_f1_mean"] if r["macro_f1_mean"] is not None else -1.0,
        )

    return sorted(agg_rows, key=sort_key, reverse=True)


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, pct=True):
    if value is None:
        return "-"
    return f"{value * 100:6.2f}%" if pct else str(value)


def compare_models(model_names, epochs=None, seeds=None, augment=False, quick=False):
    seeds = seeds or [MODEL_TRAIN_SEED]
    TRAINING_CONFIG["augmentation"] = augment
    effective_epochs = epochs if epochs is not None else TRAINING_CONFIG["epochs"]

    comparison_dir = create_comparison_dir()
    print("=" * 70)
    print("           MODEL COMPARISON")
    print("=" * 70)
    print(f"[INFO] Models : {', '.join(model_names)}")
    print(f"[INFO] Seeds  : {seeds}")
    print(f"[INFO] Epochs : {effective_epochs}{' (quick)' if quick else ''}")
    print(f"[INFO] Augment: {'ON' if augment else 'OFF'}")
    print(f"[INFO] Output : {comparison_dir.resolve()}")

    with open(comparison_dir / "comparison_config.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "models": model_names,
                "epochs": effective_epochs,
                "seeds": seeds,
                "augment": augment,
                "quick": quick,
                "created_at": datetime.now().isoformat(timespec="seconds"),
            },
            f,
            indent=4,
        )

    # One shared split so every model trains/tests on identical data
    split_dir = comparison_dir / "_split"
    split_dir.mkdir(parents=True, exist_ok=True)
    prepare_and_split_data(experiment_dir=split_dir)

    rows = []
    for model_name in model_names:
        for seed in seeds:
            print("\n" + "=" * 70)
            print(f"MODEL: {model_name} | SEED: {seed}")
            print("=" * 70)

            exp_dir = None
            try:
                exp_dir = create_experiment_dir(
                    model_name=model_name, parent_dir=comparison_dir
                )
                link_split_files(split_dir, exp_dir)

                start = time.perf_counter()
                train_model(exp_dir, model_name=model_name, epochs=effective_epochs, seed=seed)
                train_time = time.perf_counter() - start

                evaluation = evaluate_model(exp_dir)
                rows.append(build_row(model_name, seed, exp_dir, evaluation, train_time))
            except Exception as e:
                traceback.print_exc()
                rows.append(
                    {
                        "model_name": model_name,
                        "seed": seed,
                        "status": f"failed: {type(e).__name__}: {e}",
                        "epochs": effective_epochs,
                        "experiment_dir": str(exp_dir) if exp_dir else "",
                    }
                )

    summary_path = comparison_dir / "summary.csv"
    write_csv(
        summary_path,
        [{c: r.get(c, "") for c in SUMMARY_COLUMNS} for r in rows],
        SUMMARY_COLUMNS,
    )

    agg_rows = aggregate(rows, model_names)
    agg_columns = ["model_name", "runs_ok", "runs_total", "num_parameters"] + [
        f"{m}_{s}" for m in AGG_METRICS for s in ("mean", "std")
    ]
    by_model_path = comparison_dir / "summary_by_model.csv"
    write_csv(by_model_path, agg_rows, agg_columns)

    print("\n" + "=" * 100)
    print("           RANKING (by mean fall_f1, then macro_f1)")
    print("=" * 100)
    print(
        f"{'#':<3} {'MODEL':<24} {'RUNS':<6} {'PARAMS':>8} | {'FALL F1':>8} | "
        f"{'MACRO F1':>8} | {'FALL REC':>8} | {'FALL PREC':>9} | {'FNR':>8} | {'ACC':>8}"
    )
    print("-" * 100)
    for i, r in enumerate(agg_rows, 1):
        print(
            f"{i:<3} {r['model_name']:<24} {r['runs_ok']}/{r['runs_total']:<4} "
            f"{fmt(r['num_parameters'], pct=False):>8} | {fmt(r['fall_f1_mean']):>8} | "
            f"{fmt(r['macro_f1_mean']):>8} | {fmt(r['fall_recall_mean']):>8} | "
            f"{fmt(r['fall_precision_mean']):>9} | {fmt(r['fnr_mean']):>8} | "
            f"{fmt(r['accuracy_mean']):>8}"
        )

    print(f"\n[SUCCESS] Summary per run   : {summary_path.resolve()}")
    print(f"[SUCCESS] Summary per model : {by_model_path.resolve()}")

    failed = [r for r in rows if r["status"] != "ok"]
    if failed:
        print(f"[WARNING] {len(failed)} run(s) failed:")
        for r in failed:
            print(f"  - {r['model_name']} (seed {r['seed']}): {r['status']}")

    return comparison_dir, rows, failed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare fall-detection model architectures on one shared split."
    )
    parser.add_argument(
        "--models",
        type=parse_models,
        default=list(MODEL_NAMES),
        help=f"Comma-separated model names (default: all). Available: {', '.join(MODEL_NAMES)}",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Training epochs per run (default: TRAINING_CONFIG['epochs'])",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=f"Smoke test: {QUICK_EPOCHS} epochs unless --epochs is given",
    )
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Enable data augmentation during training",
    )
    parser.add_argument(
        "--seeds",
        type=parse_seeds,
        default=None,
        help=f"Comma-separated training seeds (default: {MODEL_TRAIN_SEED})",
    )
    args = parser.parse_args()

    epochs = args.epochs
    if args.quick and epochs is None:
        epochs = QUICK_EPOCHS

    _, _, failed_runs = compare_models(
        model_names=args.models,
        epochs=epochs,
        seeds=args.seeds,
        augment=args.augment,
        quick=args.quick,
    )

    sys.exit(1 if failed_runs else 0)
