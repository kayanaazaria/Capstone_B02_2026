#!/usr/bin/env python3
"""Compare feature representations with the real CNN-GRU model.

The input must be a manually annotated filtered_windows.npz containing X,
y_binary, and trial_id. Ambiguous windows (y_binary == -1) are excluded.
Outer test folds, inner validation trials, model seeds, and training settings
are paired across all representations.

Selectors and StandardScaler are fitted using inner-training trials only.
Validation loss chooses the best epoch. The untouched outer fold supplies the
reported CNN-GRU metrics.

Run from the repository root:

    python preprocessing/run_comparison.py --check-only
    python preprocessing/run_comparison.py
"""

import argparse
import copy
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from feature_selection.config import K
from feature_selection.p1_methods.mutual_information import MutualInfoSelector
from feature_selection.p1_methods.random_forest import RandomForestSelector
from feature_selection.p1_methods.rfe import RFESelector
from feature_selection.p2_methods.ica import ICASelector
from feature_selection.p2_methods.manual_variance import ManualVarianceSelector
from feature_selection.p2_methods.pca import PCASelector


ROOT = Path(__file__).resolve().parents[1]
ML_MODEL_DIR = ROOT / "ml_model"
if str(ML_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(ML_MODEL_DIR))

from config import MODEL_CONFIG, MULTI_SEED_TRAINING_SEEDS, TRAINING_CONFIG
from model import CNN1D_GRU_FallDetector


DEFAULT_DATA = (
    ROOT
    / "preprocessing/processed/now_opi_15win_025_150"
    / "manual_labels/filtered_windows.npz"
)
DEFAULT_OUTPUT_DIR = ROOT / "preprocessing/comparison_results"

METHODS = {
    "all_56_channels": None,
    "pca": lambda k: PCASelector(k=k),
    "ica": lambda k: ICASelector(k=k),
    "manual_variance": lambda k: ManualVarianceSelector(k=k),
    "mutual_information": lambda k: MutualInfoSelector(k=k),
    "rfe": lambda k: RFESelector(k=k),
    "random_forest": lambda k: RandomForestSelector(k=k),
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_data_path(value: Path) -> Path:
    return value / "filtered_windows.npz" if value.is_dir() else value


def load_manual_data(path: Path) -> dict:
    path = resolve_data_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Manual-label dataset not found: {path}")

    with np.load(path, allow_pickle=True) as data:
        required = {"X", "y_binary", "trial_id"}
        if not required.issubset(data.files):
            raise ValueError(
                f"{path} must contain {sorted(required)}; found {data.files}"
            )
        X = data["X"].astype(np.float64)
        y = data["y_binary"].astype(np.int64)
        trial_ids = data["trial_id"].astype(np.int64)
        sources = (
            data["source_csv"].astype(str)
            if "source_csv" in data.files
            else np.full(len(y), "", dtype=object)
        )

    if X.ndim != 3:
        raise ValueError(f"Expected X shaped [windows,time,channels], got {X.shape}")
    if not (len(X) == len(y) == len(trial_ids) == len(sources)):
        raise ValueError("X, y_binary, trial_id, and source_csv lengths differ")
    if not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("y_binary may contain only -1, 0, and 1")
    if not np.isfinite(X).all():
        raise ValueError("X contains NaN or Inf")

    ambiguous = y == -1
    X, y = X[~ambiguous], y[~ambiguous]
    trial_ids, sources = trial_ids[~ambiguous], sources[~ambiguous]
    unique_trials = np.unique(trial_ids)
    # A fall trial has at least one retained positive fall window. This avoids
    # the old error of reading the first window, which may precede the fall.
    trial_labels = np.array(
        [y[trial_ids == trial].max() for trial in unique_trials],
        dtype=np.int64,
    )
    trial_sources = {
        int(trial): str(sources[np.flatnonzero(trial_ids == trial)[0]])
        for trial in unique_trials
    }
    return {
        "path": str(path.resolve()),
        "X": X,
        "y": y,
        "trial_ids": trial_ids,
        "unique_trials": unique_trials,
        "trial_labels": trial_labels,
        "trial_sources": trial_sources,
        "excluded_ambiguous": int(ambiguous.sum()),
    }


def make_fold_assignments(data: dict, folds: int, inner_val_size: float, seed: int):
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    assignments = []
    for fold, (outer_train_idx, test_idx) in enumerate(
        splitter.split(data["unique_trials"], data["trial_labels"]), start=1
    ):
        outer_trials = data["unique_trials"][outer_train_idx]
        outer_labels = data["trial_labels"][outer_train_idx]
        train_trials, val_trials = train_test_split(
            outer_trials,
            test_size=inner_val_size,
            random_state=seed + fold,
            stratify=outer_labels,
        )
        assignments.append(
            {
                "fold": fold,
                "train_trials": train_trials,
                "validation_trials": val_trials,
                "test_trials": data["unique_trials"][test_idx],
            }
        )
    return assignments


def transform_windows(selector, X: np.ndarray) -> np.ndarray:
    if selector is None:
        return X.copy()
    return np.stack([selector.transform(window) for window in X])


def representation_metadata(selector, output_channels: int) -> dict:
    result = {"output_channels": int(output_channels)}
    if selector is None:
        result["kind"] = "unmodified_filtered_csi"
    elif hasattr(selector, "selected_idx") and selector.selected_idx is not None:
        result["selected_channels"] = np.asarray(
            selector.selected_idx, dtype=int
        ).tolist()
    return result


def prepare_fold_data(data: dict, assignment: dict, method: str, k: int) -> dict:
    trial_ids = data["trial_ids"]
    train_mask = np.isin(trial_ids, assignment["train_trials"])
    val_mask = np.isin(trial_ids, assignment["validation_trials"])
    test_mask = np.isin(trial_ids, assignment["test_trials"])

    X_train, y_train = data["X"][train_mask], data["y"][train_mask]
    X_val, y_val = data["X"][val_mask], data["y"][val_mask]
    X_test, y_test = data["X"][test_mask], data["y"][test_mask]

    selector = None if METHODS[method] is None else METHODS[method](k)
    started = time.perf_counter()
    if selector is not None:
        selector.fit(X_train, y_train)
    selector_fit_seconds = time.perf_counter() - started

    X_train = transform_windows(selector, X_train)
    X_val = transform_windows(selector, X_val)
    X_test = transform_windows(selector, X_test)

    channels = X_train.shape[2]
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, channels))

    def scale(X):
        return scaler.transform(X.reshape(-1, channels)).reshape(X.shape)

    return {
        "X_train": scale(X_train),
        "y_train": y_train,
        "X_val": scale(X_val),
        "y_val": y_val,
        "X_test": scale(X_test),
        "y_test": y_test,
        "test_trial_ids": trial_ids[test_mask],
        "test_trial_sources": {
            int(trial): data["trial_sources"][int(trial)]
            for trial in assignment["test_trials"]
        },
        "selector_fit_seconds": selector_fit_seconds,
        "representation": representation_metadata(selector, channels),
        "window_counts": {
            "train": int(train_mask.sum()),
            "validation": int(val_mask.sum()),
            "test": int(test_mask.sum()),
        },
    }


def make_loader(X, y, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        TensorDataset(
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        ),
        batch_size=batch_size,
        shuffle=shuffle,
    )


def predict(model, loader, device):
    probabilities, targets = [], []
    model.eval()
    with torch.no_grad():
        for X_batch, y_batch in loader:
            probabilities.extend(
                torch.sigmoid(model(X_batch.to(device))).cpu().numpy()
            )
            targets.extend(y_batch.numpy())
    return np.asarray(probabilities), np.asarray(targets, dtype=np.int64)


def binary_metrics(y_true, probabilities, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(
        y_true, predictions, labels=[0, 1]
    ).ravel()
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


def trial_event_evaluation(
    y,
    probabilities,
    trial_ids,
    trial_sources,
    threshold: float,
) -> tuple[dict, list[dict]]:
    unique_trials = np.unique(trial_ids)
    trial_true = np.array([y[trial_ids == trial].max() for trial in unique_trials])
    trial_probability = np.array(
        [probabilities[trial_ids == trial].max() for trial in unique_trials]
    )
    trial_predictions = (trial_probability >= threshold).astype(np.int64)
    details = []
    for index, trial in enumerate(unique_trials):
        mask = trial_ids == trial
        source = trial_sources[int(trial)]
        details.append(
            {
                "trial_id": int(trial),
                "source_csv": source,
                "activity": Path(source).parts[0] if source else "unknown",
                "true_label": int(trial_true[index]),
                "predicted_label": int(trial_predictions[index]),
                "maximum_window_probability": float(trial_probability[index]),
                "fall_windows": int(y[mask].sum()),
                "predicted_fall_windows": int(
                    (probabilities[mask] >= threshold).sum()
                ),
                "retained_windows": int(mask.sum()),
            }
        )
    return binary_metrics(trial_true, trial_probability, threshold), details


def train_one_seed(fold_data: dict, seed: int, args, device) -> dict:
    set_seed(seed)
    train_loader = make_loader(
        fold_data["X_train"], fold_data["y_train"], args.batch_size, True
    )
    val_loader = make_loader(
        fold_data["X_val"], fold_data["y_val"], args.batch_size, False
    )
    test_loader = make_loader(
        fold_data["X_test"], fold_data["y_test"], args.batch_size, False
    )

    positives = int((fold_data["y_train"] == 1).sum())
    negatives = int((fold_data["y_train"] == 0).sum())
    if positives == 0:
        raise ValueError("Inner training split has no positive fall windows")
    pos_weight = negatives / positives

    model_config = copy.deepcopy(MODEL_CONFIG)
    model_config["in_channels"] = int(fold_data["X_train"].shape[2])
    model = CNN1D_GRU_FallDetector(model_config=model_config).to(device)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )

    best_epoch, best_val_loss, best_state = 0, float("inf"), None
    started = time.perf_counter()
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
                validation_loss += (
                    criterion(model(X_batch), y_batch).item() * len(y_batch)
                )
        validation_loss /= len(val_loader.dataset)
        scheduler.step()
        if validation_loss < best_val_loss:
            best_epoch = epoch
            best_val_loss = validation_loss
            best_state = copy.deepcopy(model.state_dict())

    training_seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    probabilities, targets = predict(model, test_loader, device)
    event_metrics, trial_predictions = trial_event_evaluation(
        targets,
        probabilities,
        fold_data["test_trial_ids"],
        fold_data["test_trial_sources"],
        args.threshold,
    )
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_loss": float(best_val_loss),
        "pos_weight": float(pos_weight),
        "training_seconds": training_seconds,
        "model_parameters": int(sum(p.numel() for p in model.parameters())),
        "window_metrics": binary_metrics(targets, probabilities, args.threshold),
        "trial_event_metrics": event_metrics,
        "trial_predictions": trial_predictions,
    }


def summarize_runs(runs: list[dict], section: str) -> dict:
    result = {}
    for metric in ("accuracy", "fall_precision", "fall_recall", "fall_f1"):
        values = np.asarray(
            [run[section][metric] for run in runs], dtype=np.float64
        )
        result[metric] = {
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "values": values.tolist(),
        }
    for metric in ("true_negative", "false_positive", "false_negative", "true_positive"):
        result[f"total_{metric}"] = int(
            sum(run[section][metric] for run in runs)
        )
    return result


def summarize_fold_means(fold_groups: list[list[dict]], section: str) -> dict:
    result = {}
    for metric in ("accuracy", "fall_precision", "fall_recall", "fall_f1"):
        values = np.asarray(
            [
                np.mean([run[section][metric] for run in fold_group])
                for fold_group in fold_groups
            ],
            dtype=np.float64,
        )
        result[metric] = {
            "mean": float(values.mean()),
            "std_across_folds": (
                float(values.std(ddof=1)) if len(values) > 1 else 0.0
            ),
            "fold_means": values.tolist(),
        }
    return result


def output_path(value: Path | None) -> Path:
    if value is not None:
        return value
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_OUTPUT_DIR / f"cnn_gru_feature_comparison_{timestamp}.json"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
        help="manual-label .npz file, or its containing directory",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=list(METHODS),
        help="representations to compare (default: all seven)",
    )
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--folds", "--n-folds", dest="folds", type=int, default=5)
    parser.add_argument("--inner-val-size", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--training-seeds",
        type=int,
        nargs="+",
        default=list(MULTI_SEED_TRAINING_SEEDS),
    )
    parser.add_argument("--epochs", type=int, default=TRAINING_CONFIG["epochs"])
    parser.add_argument(
        "--batch-size", type=int, default=TRAINING_CONFIG["batch_size"]
    )
    parser.add_argument(
        "--learning-rate", type=float, default=TRAINING_CONFIG["learning_rate"]
    )
    parser.add_argument(
        "--weight-decay", type=float, default=TRAINING_CONFIG["weight_decay"]
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=TRAINING_CONFIG["classification_threshold"],
    )
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="validate labels and paired fold assignments without training",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    if not 0 < args.inner_val_size < 0.5:
        raise ValueError("--inner-val-size must be between 0 and 0.5")
    if args.k < 1:
        raise ValueError("--k must be positive")
    if len(args.training_seeds) != len(set(args.training_seeds)):
        raise ValueError("--training-seeds must not contain duplicates")

    data = load_manual_data(args.data)
    if args.k > data["X"].shape[2]:
        raise ValueError(f"--k cannot exceed {data['X'].shape[2]} input channels")
    assignments = make_fold_assignments(
        data, args.folds, args.inner_val_size, args.split_seed
    )

    print(
        f"Loaded {len(data['X'])} usable windows from "
        f"{len(data['unique_trials'])} trials; excluded "
        f"{data['excluded_ambiguous']} ambiguous windows"
    )
    print(f"Input shape: {data['X'].shape[1:]}; methods: {', '.join(args.methods)}")
    for assignment in assignments:
        test_labels = np.array(
            [
                data["y"][data["trial_ids"] == trial].max()
                for trial in assignment["test_trials"]
            ]
        )
        print(
            f"Fold {assignment['fold']}: "
            f"train={len(assignment['train_trials'])} trials, "
            f"validation={len(assignment['validation_trials'])}, "
            f"test={len(assignment['test_trials'])} "
            f"(fall={int(test_labels.sum())}, "
            f"non-fall={int((test_labels == 0).sum())})"
        )
    if args.check_only:
        print("[CHECK ONLY] Manual labels and paired fold assignments passed.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    result = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "design": (
            "paired stratified outer folds grouped by trial_id; inner grouped "
            "validation selects the CNN-GRU epoch; selectors and scaler fit "
            "on inner-training trials only"
        ),
        "data": {
            "source": data["path"],
            "usable_windows": int(len(data["X"])),
            "excluded_ambiguous": data["excluded_ambiguous"],
            "input_shape": list(data["X"].shape[1:]),
            "trials": int(len(data["unique_trials"])),
            "label_source": "manual y_binary",
        },
        "config": {
            "methods": args.methods,
            "k": args.k,
            "folds": args.folds,
            "inner_val_size": args.inner_val_size,
            "split_seed": args.split_seed,
            "training_seeds": args.training_seeds,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "threshold": args.threshold,
            "device": str(device),
            "base_model": MODEL_CONFIG,
        },
        "fold_assignments": [],
        "methods": {},
    }
    for assignment in assignments:
        result["fold_assignments"].append(
            {
                "fold": assignment["fold"],
                "train_trial_ids": assignment["train_trials"].astype(int).tolist(),
                "validation_trial_ids": assignment[
                    "validation_trials"
                ].astype(int).tolist(),
                "test_trial_ids": assignment["test_trials"].astype(int).tolist(),
                "test_sources": [
                    data["trial_sources"][int(trial)]
                    for trial in assignment["test_trials"]
                ],
            }
        )

    out = output_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    result["status"] = "running"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    total_models = len(args.methods) * args.folds * len(args.training_seeds)
    print(f"Training {total_models} CNN-GRU models on {device}")
    for method in args.methods:
        print(f"\n=== {method} ===")
        method_runs, fold_groups, fold_details = [], [], []
        for assignment in assignments:
            fold_data = prepare_fold_data(data, assignment, method, args.k)
            group = []
            for seed in args.training_seeds:
                print(
                    f"{method}: fold {assignment['fold']}/{args.folds}, seed {seed}"
                )
                run = train_one_seed(fold_data, seed, args, device)
                run["fold"] = assignment["fold"]
                method_runs.append(run)
                group.append(run)
                metrics = run["window_metrics"]
                print(
                    f"  accuracy={metrics['accuracy']:.3f}, "
                    f"precision={metrics['fall_precision']:.3f}, "
                    f"recall={metrics['fall_recall']:.3f}, "
                    f"F1={metrics['fall_f1']:.3f}"
                )
            fold_groups.append(group)
            fold_details.append(
                {
                    "fold": assignment["fold"],
                    "selector_fit_seconds": fold_data["selector_fit_seconds"],
                    "representation": fold_data["representation"],
                    "windows": fold_data["window_counts"],
                    "runs": group,
                }
            )

        result["methods"][method] = {
            "folds": fold_details,
            "window_summary_all_runs": summarize_runs(
                method_runs, "window_metrics"
            ),
            "trial_event_summary_all_runs": summarize_runs(
                method_runs, "trial_event_metrics"
            ),
            "fold_mean_summary": {
                "window_metrics": summarize_fold_means(
                    fold_groups, "window_metrics"
                ),
                "trial_event_metrics": summarize_fold_means(
                    fold_groups, "trial_event_metrics"
                ),
            },
        }
        # A complete default run trains 105 models. Preserve every completed
        # method so an interruption does not discard hours of finished work.
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    result["status"] = "complete"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved: {out.resolve()}")
    print("\n=== CNN-GRU window results: seed mean within fold, then fold mean ===")
    ranked = sorted(
        result["methods"].items(),
        key=lambda item: item[1]["fold_mean_summary"]["window_metrics"][
            "fall_f1"
        ]["mean"],
        reverse=True,
    )
    for method, method_result in ranked:
        summary = method_result["fold_mean_summary"]["window_metrics"]
        print(
            f"{method:20s} "
            f"accuracy={summary['accuracy']['mean']:.3f}, "
            f"precision={summary['fall_precision']['mean']:.3f}, "
            f"recall={summary['fall_recall']['mean']:.3f}, "
            f"F1={summary['fall_f1']['mean']:.3f}"
        )


if __name__ == "__main__":
    main()
