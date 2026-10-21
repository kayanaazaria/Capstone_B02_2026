#!/usr/bin/env python3
"""Quick classical-ML baseline comparison against the CNN-GRU.

Standalone, read-only companion to run_comparison.py. It consumes the exact
same manual-label dataset (filtered_windows.npz with X, y_binary, trial_id)
and reproduces run_comparison.py's trial-grouped fold construction
(StratifiedKFold over trials, 5 folds, inner-val split, split_seed=42) so the
numbers are comparable to the deep model. The only difference is the model:
each 1.5s window [150, 56] is reduced to per-window features by the SAME
deployment feature extractor the SVM uses on the Orange Pi
(live_continuous.features.extract_features_batch, 784 features), then Random
Forest / SVM(RBF) / Gradient Boosting / Logistic Regression are trained. Fall
(positive) metrics mirror the CNN-GRU report.

Using the deployment feature set (not a richer offline fork) keeps every
classical baseline on the exact feature space the shipped SVM is evaluated and
run on, so the SVM numbers here are directly comparable to ml_classical's
train_eval/export and nested-CV results. The SVM hyper-parameters
(C=2.0, gamma=0.002) are the nested-CV picks from cross_validate_svm.py.

Run from the repository root:

    python ml_classical/compare_classical_ml.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Single source of truth for the SVM feature space: the exact pure-NumPy
# extractor that runs at training time and on the Orange Pi at inference.
from live_continuous.features import FEATURE_COUNT, extract_features_batch
DEFAULT_DATA = (
    ROOT
    / "preprocessing/processed/all_rooms_15win_cutoff10"
    / "manual_labels/filtered_windows.npz"
)

# Match run_comparison.py defaults.
SPLIT_SEED = 42
N_FOLDS = 5
INNER_VAL_SIZE = 0.2
THRESHOLD = 0.5


def load_manual_data(path: Path) -> dict:
    if path.is_dir():
        path = path / "filtered_windows.npz"
    with np.load(path, allow_pickle=True) as data:
        X = data["X"].astype(np.float64)
        y = data["y_binary"].astype(np.int64)
        trial_ids = data["trial_id"].astype(np.int64)
    keep = y != -1  # drop ambiguous boundary windows, as the CNN-GRU does
    X, y, trial_ids = X[keep], y[keep], trial_ids[keep]
    unique_trials = np.unique(trial_ids)
    trial_labels = np.array(
        [y[trial_ids == t].max() for t in unique_trials], dtype=np.int64
    )
    return {
        "X": X,
        "y": y,
        "trial_ids": trial_ids,
        "unique_trials": unique_trials,
        "trial_labels": trial_labels,
    }


def make_fold_assignments(data: dict):
    """Identical construction to run_comparison.make_fold_assignments."""
    splitter = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SPLIT_SEED)
    assignments = []
    for fold, (outer_train_idx, test_idx) in enumerate(
        splitter.split(data["unique_trials"], data["trial_labels"]), start=1
    ):
        outer_trials = data["unique_trials"][outer_train_idx]
        outer_labels = data["trial_labels"][outer_train_idx]
        train_trials, _val_trials = train_test_split(
            outer_trials,
            test_size=INNER_VAL_SIZE,
            random_state=SPLIT_SEED + fold,
            stratify=outer_labels,
        )
        # Classical models need no early-stopping validation set, so the inner
        # validation trials fold back into training. Test trials stay held out,
        # exactly the windows the CNN-GRU reports on would not be identical, but
        # the held-out TEST trials per fold are the same set.
        assignments.append(
            {
                "fold": fold,
                "train_trials": np.concatenate([train_trials, _val_trials]),
                "test_trials": data["unique_trials"][test_idx],
            }
        )
    return assignments


def fall_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "fall_precision": precision,
        "fall_recall": recall,
        "fall_f1": f1,
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def positive_scores(model, X: np.ndarray) -> np.ndarray:
    """Per-window score for the fall class, used for per-event aggregation.

    Prefers calibrated probabilities; falls back to a 0..1 min-max of the SVM
    decision function. Only the per-trial ordering/thresholding matters here.
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    scores = model.decision_function(X)
    lo, hi = scores.min(), scores.max()
    return (scores - lo) / (hi - lo) if hi > lo else np.zeros_like(scores)


def event_metrics(y_true, scores, trial_ids, threshold) -> dict:
    """Per-trial event metrics: a trial is predicted fall if its maximum
    window score crosses the threshold. Mirrors run_comparison.trial_event."""
    trials = np.unique(trial_ids)
    t_true = np.array([int(y_true[trial_ids == t].max()) for t in trials])
    t_score = np.array([float(scores[trial_ids == t].max()) for t in trials])
    t_pred = (t_score >= threshold).astype(np.int64)
    return fall_metrics(t_true, t_pred)


def build_models(seed: int) -> dict:
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
        "svm_rbf": SVC(
            kernel="rbf", C=2.0, gamma=0.002, class_weight="balanced",
            probability=True, random_state=seed,
        ),
        "gradient_boosting": GradientBoostingClassifier(random_state=seed),
        "logistic_regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=seed
        ),
    }


def aggregate(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    return {"mean": float(arr.mean()), "std": float(arr.std()), "values": arr.tolist()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--seed", type=int, default=SPLIT_SEED)
    ap.add_argument("--output", type=Path, default=ROOT / "ml_classical/classical_ml_quick.json")
    args = ap.parse_args()

    data = load_manual_data(args.data)
    feats_all = extract_features_batch(data["X"])
    assert feats_all.shape[1] == FEATURE_COUNT
    assignments = make_fold_assignments(data)

    print(f"Windows: {len(data['y'])}  (fall={int((data['y']==1).sum())}, "
          f"non-fall={int((data['y']==0).sum())})")
    print(f"Feature dimension per window: {feats_all.shape[1]}")
    print(f"Folds: {N_FOLDS} (trial-grouped, split_seed={SPLIT_SEED})\n")

    model_names = list(build_models(args.seed).keys())
    per_fold_window = {name: [] for name in model_names}
    per_fold_event = {name: [] for name in model_names}

    for a in assignments:
        train_mask = np.isin(data["trial_ids"], a["train_trials"])
        test_mask = np.isin(data["trial_ids"], a["test_trials"])
        X_tr, y_tr = feats_all[train_mask], data["y"][train_mask]
        X_te, y_te = feats_all[test_mask], data["y"][test_mask]
        test_trial_ids = data["trial_ids"][test_mask]

        scaler = StandardScaler().fit(X_tr)  # fit on train fold only
        X_tr_s, X_te_s = scaler.transform(X_tr), scaler.transform(X_te)

        for name, model in build_models(args.seed).items():
            model.fit(X_tr_s, y_tr)
            y_pred = model.predict(X_te_s)
            per_fold_window[name].append(fall_metrics(y_te, y_pred))
            scores = positive_scores(model, X_te_s)
            per_fold_event[name].append(
                event_metrics(y_te, scores, test_trial_ids, THRESHOLD)
            )

    def summarize(per_fold):
        out = {}
        for name in model_names:
            folds = per_fold[name]
            out[name] = {
                metric: aggregate([f[metric] for f in folds])
                for metric in ("accuracy", "fall_precision", "fall_recall", "fall_f1")
            }
            out[name]["false_positive_total"] = int(sum(f["false_positive"] for f in folds))
            out[name]["false_negative_total"] = int(sum(f["false_negative"] for f in folds))
        return out

    summary_window = summarize(per_fold_window)
    summary_event = summarize(per_fold_event)

    for label, summ in [("PER-WINDOW", summary_window), ("PER-EVENT (per-trial)", summary_event)]:
        print(f"\n=== {label} (held-out test folds) ===")
        print(f"{'model':20s} {'acc':>7s} {'f_prec':>7s} {'f_rec':>7s} {'f_f1':>7s} {'FP':>4s} {'FN':>4s}")
        print("-" * 60)
        for name in model_names:
            s = summ[name]
            print(f"{name:20s} "
                  f"{s['accuracy']['mean']:7.3f} "
                  f"{s['fall_precision']['mean']:7.3f} "
                  f"{s['fall_recall']['mean']:7.3f} "
                  f"{s['fall_f1']['mean']:7.3f} "
                  f"{s['false_positive_total']:4d} "
                  f"{s['false_negative_total']:4d}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "data": str(args.data),
        "n_folds": N_FOLDS,
        "split_seed": SPLIT_SEED,
        "threshold": THRESHOLD,
        "feature_dim": int(feats_all.shape[1]),
        "evaluation_set": "held-out test folds (trial-grouped)",
        "summary_window": summary_window,
        "summary_event": summary_event,
    }, indent=2), encoding="utf-8")
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
