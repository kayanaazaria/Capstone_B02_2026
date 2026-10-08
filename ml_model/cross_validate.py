"""Paired, trial-grouped cross-validation for CSI window configurations.

The outer fold is used only for evaluation. Inside each outer training fold, a
trial-grouped validation split selects the best epoch. All windows from one
trial stay together, and the scaler and class weight are fitted using only the
inner training trials.
"""

import argparse
import copy
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from config import MODEL_CONFIG, TRAINING_CONFIG
from model import CNN1D_GRU_FallDetector


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASETS = {
    "1.5s": (
        BASE_DIR.parent
        / "preprocessing/processed/now_opi_15win_025_150"
        / "manual_labels/filtered_windows.npz"
    ),
    "2.0s": (
        BASE_DIR.parent
        / "preprocessing/processed/now_opi_2win_025_200"
        / "manual_labels/filtered_windows.npz"
    ),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_dataset(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("Use NAME=PATH, for example 1.5s=path/to/data.npz")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("Both dataset name and path are required")
    return name.strip(), Path(path.strip())


def load_dataset(path: Path) -> dict:
    with np.load(path, allow_pickle=True) as data:
        required = {"X", "y_binary", "trial_id"}
        if not required.issubset(data.files):
            raise ValueError(f"{path} must contain {sorted(required)}")
        X = data["X"].astype(np.float64)
        y = data["y_binary"].astype(np.int64)
        trial_id = data["trial_id"].astype(np.int64)
        source_csv = (
            data["source_csv"].astype(str)
            if "source_csv" in data.files
            else np.array([""] * len(y))
        )

    if not (len(X) == len(y) == len(trial_id) == len(source_csv)):
        raise ValueError(f"Array lengths do not match in {path}")
    if not np.isin(y, [-1, 0, 1]).all():
        raise ValueError(f"Unexpected labels in {path}; expected -1, 0, or 1")
    keep = y != -1
    X, y, trial_id, source_csv = X[keep], y[keep], trial_id[keep], source_csv[keep]
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError(f"NaN or Inf found in {path}")

    unique_trials = np.unique(trial_id)
    trial_labels = np.array([y[trial_id == trial].max() for trial in unique_trials])
    trial_sources = {
        int(trial): str(source_csv[np.flatnonzero(trial_id == trial)[0]])
        for trial in unique_trials
    }
    return {
        "path": str(path.resolve()),
        "X": X,
        "y": y,
        "trial_id": trial_id,
        "unique_trials": unique_trials,
        "trial_labels": trial_labels,
        "trial_sources": trial_sources,
        "excluded_ambiguous": int((~keep).sum()),
    }


def scale_fold(X_train, X_val, X_test):
    channels = X_train.shape[2]
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, channels))

    def transform(X):
        return scaler.transform(X.reshape(-1, channels)).reshape(X.shape)

    return transform(X_train), transform(X_val), transform(X_test)


def loader(X, y, batch_size: int, shuffle: bool) -> DataLoader:
    dataset = TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def predict(model, data_loader, device) -> tuple[np.ndarray, np.ndarray]:
    probabilities, targets = [], []
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in data_loader:
            logits = model(X_batch.to(device))
            probabilities.extend(torch.sigmoid(logits).cpu().numpy())
            targets.extend(y_batch.numpy())
    return np.asarray(probabilities), np.asarray(targets, dtype=np.int64)


def binary_metrics(y_true, probabilities, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "fall_precision": float(precision),
        "fall_recall": float(recall),
        "fall_f1": float(f1),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def trial_metrics(y, probabilities, trial_ids, threshold: float) -> dict:
    unique_trials = np.unique(trial_ids)
    trial_true = np.array([y[trial_ids == trial].max() for trial in unique_trials])
    trial_probability = np.array(
        [probabilities[trial_ids == trial].max() for trial in unique_trials]
    )
    return binary_metrics(trial_true, trial_probability, threshold)


def train_one_fold(dataset, train_trials, val_trials, test_trials, args, fold_index, device, seed=None):
    trial_ids = dataset["trial_id"]
    train_mask = np.isin(trial_ids, train_trials)
    val_mask = np.isin(trial_ids, val_trials)
    test_mask = np.isin(trial_ids, test_trials)

    X_train, y_train = dataset["X"][train_mask], dataset["y"][train_mask]
    X_val, y_val = dataset["X"][val_mask], dataset["y"][val_mask]
    X_test, y_test = dataset["X"][test_mask], dataset["y"][test_mask]
    X_train, X_val, X_test = scale_fold(X_train, X_val, X_test)

    fold_seed = args.training_seed + fold_index if seed is None else seed
    set_seed(fold_seed)
    train_loader = loader(X_train, y_train, args.batch_size, True)
    val_loader = loader(X_val, y_val, args.batch_size, False)
    test_loader = loader(X_test, y_test, args.batch_size, False)

    positives = int((y_train == 1).sum())
    negatives = int((y_train == 0).sum())
    if positives == 0:
        raise ValueError(f"Fold {fold_index} has no positive training windows")
    pos_weight_value = negatives / positives
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    )
    model = CNN1D_GRU_FallDetector(model_config=MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )

    best_epoch, best_val_loss, best_state = 0, float("inf"), None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                validation_loss += criterion(model(X_batch), y_batch).item() * len(y_batch)
        validation_loss /= len(val_loader.dataset)
        scheduler.step()
        if validation_loss < best_val_loss:
            best_epoch = epoch
            best_val_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    test_probabilities, test_targets = predict(model, test_loader, device)
    window_result = binary_metrics(test_targets, test_probabilities, args.threshold)
    event_result = trial_metrics(
        test_targets,
        test_probabilities,
        trial_ids[test_mask],
        args.threshold,
    )
    return {
        "fold": fold_index,
        "seed": fold_seed,
        "best_epoch": best_epoch,
        "best_val_loss": float(best_val_loss),
        "pos_weight": float(pos_weight_value),
        "trials": {
            "train": int(len(train_trials)),
            "validation": int(len(val_trials)),
            "test": int(len(test_trials)),
        },
        "windows": {
            "train": int(train_mask.sum()),
            "validation": int(val_mask.sum()),
            "test": int(test_mask.sum()),
        },
        "window_metrics": window_result,
        "trial_event_metrics": event_result,
    }


def summarize(folds: list[dict], section: str) -> dict:
    metric_names = ["accuracy", "fall_precision", "fall_recall", "fall_f1"]
    result = {}
    for metric in metric_names:
        values = np.array([fold[section][metric] for fold in folds], dtype=float)
        result[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "values": values.tolist(),
        }
    for metric in ["true_negative", "false_positive", "false_negative", "true_positive"]:
        result[f"total_{metric}"] = int(sum(fold[section][metric] for fold in folds))
    return result


def summarize_fold_seed_means(fold_groups: list[list[dict]], section: str) -> dict:
    """Separate variation between held-out folds from variation between seeds."""
    result = {}
    for metric in ["accuracy", "fall_precision", "fall_recall", "fall_f1"]:
        fold_means = np.array([
            np.mean([run[section][metric] for run in group])
            for group in fold_groups
        ], dtype=float)
        result[metric] = {
            "mean": float(fold_means.mean()),
            "std_across_folds": float(fold_means.std(ddof=1)) if len(fold_means) > 1 else 0.0,
            "fold_means": fold_means.tolist(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        action="append",
        type=parse_dataset,
        help="Dataset as NAME=PATH; repeat to compare datasets (defaults to 1.5s and 2.0s)",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--inner-val-size", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument(
        "--training-seeds", type=int, nargs="+",
        help="train every outer fold with each listed seed, e.g. 42 12345 2026",
    )
    parser.add_argument("--epochs", type=int, default=TRAINING_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=TRAINING_CONFIG["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=TRAINING_CONFIG["learning_rate"])
    parser.add_argument("--weight-decay", type=float, default=TRAINING_CONFIG["weight_decay"])
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=BASE_DIR / "cv_experiments")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate datasets and fold assignments without training",
    )
    args = parser.parse_args()

    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    if not 0 < args.inner_val_size < 0.5:
        raise ValueError("--inner-val-size must be between 0 and 0.5")
    if args.training_seeds and len(args.training_seeds) != len(set(args.training_seeds)):
        raise ValueError("--training-seeds must not contain duplicates")
    dataset_paths = dict(args.dataset) if args.dataset else DEFAULT_DATASETS
    datasets = {name: load_dataset(path) for name, path in dataset_paths.items()}

    canonical = next(iter(datasets.values()))
    for name, dataset in datasets.items():
        if not np.array_equal(dataset["unique_trials"], canonical["unique_trials"]):
            raise ValueError(f"{name} does not contain the same trial IDs as the other datasets")
        if not np.array_equal(dataset["trial_labels"], canonical["trial_labels"]):
            raise ValueError(f"{name} does not have the same trial-level labels")

    splitter = StratifiedKFold(
        n_splits=args.folds,
        shuffle=True,
        random_state=args.split_seed,
    )
    outer_splits = list(
        splitter.split(canonical["unique_trials"], canonical["trial_labels"])
    )
    fold_assignments = []
    for fold_index, (outer_train_index, test_index) in enumerate(outer_splits, start=1):
        outer_train_trials = canonical["unique_trials"][outer_train_index]
        outer_train_labels = canonical["trial_labels"][outer_train_index]
        train_trials, val_trials = train_test_split(
            outer_train_trials,
            test_size=args.inner_val_size,
            random_state=args.split_seed + fold_index,
            stratify=outer_train_labels,
        )
        test_trials = canonical["unique_trials"][test_index]
        fold_assignments.append((train_trials, val_trials, test_trials))
        test_labels = canonical["trial_labels"][test_index]
        print(
            f"Fold {fold_index}: train={len(train_trials)}, val={len(val_trials)}, "
            f"test={len(test_trials)} (fall trials={int(test_labels.sum())}, "
            f"non-fall trials={int((test_labels == 0).sum())})"
        )

    for name, dataset in datasets.items():
        print(
            f"Dataset {name}: {len(dataset['y'])} usable windows, "
            f"{dataset['excluded_ambiguous']} ambiguous excluded, "
            f"shape={dataset['X'].shape[1:]}"
        )
    if args.check_only:
        print("[CHECK ONLY] Dataset and fold validation passed; no models were trained.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    mode = "multiseed_" if args.training_seeds else ""
    run_dir = args.output / f"paired_grouped_{args.folds}fold_{mode}{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}; results will be saved to {run_dir.resolve()}")

    output = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "design": "paired stratified outer folds grouped by trial_id with inner trial validation",
        "device": str(device),
        "config": {
            "folds": args.folds,
            "inner_val_size": args.inner_val_size,
            "split_seed": args.split_seed,
            "training_seed": args.training_seed if not args.training_seeds else None,
            "training_seeds": args.training_seeds,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "threshold": args.threshold,
            "model": MODEL_CONFIG,
        },
        "fold_assignments": [],
        "datasets": {},
    }
    for fold_index, (train_trials, val_trials, test_trials) in enumerate(
        fold_assignments, start=1
    ):
        output["fold_assignments"].append(
            {
                "fold": fold_index,
                "train_trial_ids": train_trials.astype(int).tolist(),
                "validation_trial_ids": val_trials.astype(int).tolist(),
                "test_trial_ids": test_trials.astype(int).tolist(),
                "test_sources": [
                    canonical["trial_sources"][int(trial)] for trial in test_trials
                ],
            }
        )

    for name, dataset in datasets.items():
        print(f"\n=== {name} ===")
        fold_results = []
        fold_groups = []
        for fold_index, (train_trials, val_trials, test_trials) in enumerate(
            fold_assignments, start=1
        ):
            seeds = args.training_seeds or [args.training_seed + fold_index]
            group = []
            for seed in seeds:
                print(f"Training {name}, fold {fold_index}/{args.folds}, seed {seed}")
                result = train_one_fold(
                    dataset,
                    train_trials,
                    val_trials,
                    test_trials,
                    args,
                    fold_index,
                    device,
                    seed=seed,
                )
                fold_results.append(result)
                group.append(result)
                metrics = result["window_metrics"]
                print(
                    f"  F1={metrics['fall_f1']:.3f}, recall={metrics['fall_recall']:.3f}, "
                    f"precision={metrics['fall_precision']:.3f}"
                )
            fold_groups.append(group)
        output["datasets"][name] = {
            "source": dataset["path"],
            "usable_windows": int(len(dataset["y"])),
            "excluded_ambiguous": dataset["excluded_ambiguous"],
            "folds": fold_results,
            "window_summary": summarize(fold_results, "window_metrics"),
            "trial_event_summary": summarize(fold_results, "trial_event_metrics"),
        }
        if args.training_seeds:
            output["datasets"][name]["by_seed"] = {
                str(seed): {
                    "window_summary": summarize(
                        [run for run in fold_results if run["seed"] == seed],
                        "window_metrics",
                    ),
                    "trial_event_summary": summarize(
                        [run for run in fold_results if run["seed"] == seed],
                        "trial_event_metrics",
                    ),
                }
                for seed in args.training_seeds
            }
            output["datasets"][name]["fold_mean_summary"] = {
                "window_metrics": summarize_fold_seed_means(fold_groups, "window_metrics"),
                "trial_event_metrics": summarize_fold_seed_means(
                    fold_groups, "trial_event_metrics"
                ),
            }

    output_path = run_dir / "results.json"
    output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(f"\nSaved cross-validation results to {output_path.resolve()}")
    for name, result in output["datasets"].items():
        summary = (
            result["fold_mean_summary"]["window_metrics"]
            if args.training_seeds else result["window_summary"]
        )
        std_key = "std_across_folds" if args.training_seeds else "std"
        print(
            f"{name}: fall F1={summary['fall_f1']['mean']:.3f} +/- "
            f"{summary['fall_f1'][std_key]:.3f}, recall="
            f"{summary['fall_recall']['mean']:.3f} +/- "
            f"{summary['fall_recall'][std_key]:.3f}"
        )


if __name__ == "__main__":
    main()
