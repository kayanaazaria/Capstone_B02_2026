"""Score saved multi-seed checkpoints on their held-out test windows.

Run after training; this script does not train or select a model.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from cross_validate import binary_metrics, loader, predict
from model import CNN1D_GRU_FallDetector
from run_multi_seed import summarize


def evaluate_experiment(experiment_dir: Path):
    summary_path = experiment_dir / "multi_seed_summary.json"
    split_path = experiment_dir / "v1_split.npz"
    validation = json.loads(summary_path.read_text(encoding="utf-8"))
    with np.load(split_path) as data:
        X_test, y_test = data["X_test"], data["y_test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    for val_run in validation["runs"]:
        seed = val_run["seed"]
        seed_dir = experiment_dir / f"seed_{seed}"
        config = json.loads((seed_dir / "config.json").read_text(encoding="utf-8"))
        if config["training"]["random_seed"] != seed:
            raise ValueError(f"Saved training seed does not match {seed_dir}")
        threshold = config["training"]["classification_threshold"]
        if threshold != validation["threshold"]:
            raise ValueError(f"Threshold mismatch in {seed_dir}")

        model = CNN1D_GRU_FallDetector(model_config=config["model"]).to(device)
        model.load_state_dict(
            torch.load(seed_dir / "best_model.pt", map_location=device, weights_only=True)
        )
        test_loader = loader(X_test, y_test, config["training"]["batch_size"], False)
        probabilities, targets = predict(model, test_loader, device)
        metrics = binary_metrics(targets, probabilities, threshold)
        results.append({
            "seed": seed,
            "best_epoch": val_run["best_epoch"],
            "validation_metrics": val_run["validation_metrics"],
            "test_metrics": metrics,
        })
        val = val_run["validation_metrics"]
        print(
            f"{experiment_dir.name} seed={seed}: "
            f"val recall={val['fall_recall']:.3f}, test recall={metrics['fall_recall']:.3f}; "
            f"val F1={val['fall_f1']:.3f}, test F1={metrics['fall_f1']:.3f}; "
            f"test FP={metrics['false_positive']}, FN={metrics['false_negative']}"
        )

    report = {
        "experiment_name": experiment_dir.name,
        "split_source": str(split_path.resolve()),
        "split_seed": validation["split_seed"],
        "evaluation_unit": "window",
        "test_windows": int(len(y_test)),
        "threshold": validation["threshold"],
        "runs": results,
        "validation_summary": validation["summary"],
        "test_summary": summarize(results, metrics_key="test_metrics"),
    }
    report_path = experiment_dir / "multi_seed_test_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved: {report_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, action="append", required=True,
                        help="multi-seed experiment directory; repeat for each configuration")
    args = parser.parse_args()
    for experiment_dir in args.experiment:
        evaluate_experiment(experiment_dir)


if __name__ == "__main__":
    main()
