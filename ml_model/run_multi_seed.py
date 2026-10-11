"""Compare training seeds on one fixed trial split using validation windows only.

Run from the repository root with: python ml_model/run_multi_seed.py
The held-out test arrays are saved with the split but are never read here.
"""

import json
from datetime import datetime

import numpy as np
import torch

from config import (
    DATA_PATH,
    EXPERIMENTS_DIR,
    EXPERIMENT_PREFIX,
    MULTI_SEED_TRAINING_SEEDS,
    SPLIT_SEED,
    TRAINING_CONFIG,
)
from cross_validate import binary_metrics, loader, predict
from model import CNN1D_GRU_FallDetector
from split_v1 import prepare_and_split_data
from train_v1 import train_model


def validate_seeds(seeds):
    if not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("MULTI_SEED_TRAINING_SEEDS must contain integer seeds")
    if len(seeds) != len(set(seeds)):
        raise ValueError("MULTI_SEED_TRAINING_SEEDS must not contain duplicates")


def create_multi_seed_dir():
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"multi_seed_{EXPERIMENT_PREFIX}_{timestamp}"
    experiment_dir = EXPERIMENTS_DIR / base_name
    counter = 1
    while experiment_dir.exists():
        experiment_dir = EXPERIMENTS_DIR / f"{base_name}_{counter:02d}"
        counter += 1
    experiment_dir.mkdir()
    return experiment_dir


def evaluate_validation(experiment_dir, split_path, device):
    with np.load(split_path) as data:
        X_val, y_val = data["X_val"], data["y_val"]

    model = CNN1D_GRU_FallDetector().to(device)
    model.load_state_dict(
        torch.load(experiment_dir / "best_model.pt", map_location=device, weights_only=True)
    )
    val_loader = loader(X_val, y_val, TRAINING_CONFIG["batch_size"], False)
    probabilities, targets = predict(model, val_loader, device)
    return binary_metrics(
        targets, probabilities, TRAINING_CONFIG["classification_threshold"]
    )


def summarize(runs, metrics_key="validation_metrics"):
    metric_names = (
        "accuracy",
        "fall_precision",
        "fall_recall",
        "fall_f1",
        "false_positive",
        "false_negative",
    )
    summary = {}
    for metric in metric_names:
        values = [run[metrics_key][metric] for run in runs]
        summary[metric] = {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "values": values,
        }
    return summary


def main():
    seeds = list(MULTI_SEED_TRAINING_SEEDS)
    validate_seeds(seeds)

    experiment_dir = create_multi_seed_dir()
    split_path = experiment_dir / "v1_split.npz"
    print(f"[INFO] Split seed: {SPLIT_SEED}; training seeds: {seeds}")
    print(f"[INFO] Output: {experiment_dir.resolve()}")
    prepare_and_split_data(experiment_dir=experiment_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs = []
    for seed in seeds:
        seed_dir = experiment_dir / f"seed_{seed}"
        print(f"\n[INFO] Training seed {seed}")
        train_model(
            experiment_dir=seed_dir,
            training_seed=seed,
            split_path=split_path,
        )
        metrics = evaluate_validation(seed_dir, split_path, device)
        config = json.loads((seed_dir / "config.json").read_text(encoding="utf-8"))
        result = {
            "seed": seed,
            "best_epoch": config["results"]["best_epoch"],
            "best_val_loss": config["results"]["best_val_loss"],
            "validation_metrics": metrics,
        }
        (seed_dir / "validation.json").write_text(
            json.dumps(result, indent=2), encoding="utf-8"
        )
        runs.append(result)
        print(
            f"[VAL] seed={seed} F1={metrics['fall_f1']:.3f} "
            f"recall={metrics['fall_recall']:.3f} "
            f"FP={metrics['false_positive']} FN={metrics['false_negative']}"
        )

    summary = {
        "data_source": str(DATA_PATH.resolve()),
        "split_source": str(split_path.resolve()),
        "split_seed": SPLIT_SEED,
        "training_seeds": seeds,
        "evaluation_set": "validation",
        "evaluation_unit": "window",
        "threshold": TRAINING_CONFIG["classification_threshold"],
        "runs": runs,
        "summary": summarize(runs),
    }
    summary_path = experiment_dir / "multi_seed_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SUCCESS] Summary saved to: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
