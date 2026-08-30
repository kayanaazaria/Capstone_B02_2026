#!/usr/bin/env python3
"""
quick_check.py — Fast preprocessing sanity check (trial-level split)
========================================================================
Capstone Fall Detection DTETI UGM 2026 | B-02 | P2

Loads a preprocessing pipeline version's output (windows.npz) and runs a
cheap logistic regression as a proxy: does this preprocessing config
produce separable classes? This is NOT the real evaluation -- that's the
1D-CNN+GRU. It's a fast gate to catch obviously bad preprocessing choices
before spending time on a full training run.

Splits by TRIAL, not by window. With 1.5s windows at 0.25s stride (83%
overlap), consecutive windows from the same trial are near-duplicates --
a random window-level split lets near-identical windows land in both train
and test, which inflates the score without meaning anything. Splitting by
trial_id (saved by preprocess_pipeline_v1.py) avoids that.

Usage:
    python quick_check.py --data ./processed/v1
    python quick_check.py --data ./processed/v1_1 --out ./quick_check/v1_1.json
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, recall_score, accuracy_score


def trial_level_kfold(trial_ids, y, n_folds=5, seed=42):
    """Yields (train_mask, test_mask) for n_folds trial-level folds, stratified
    by class. Same logic as run_comparison.py's version, kept identical on
    purpose so ablation-series results and feature-selection results are
    directly comparable."""
    rng = np.random.RandomState(seed)
    unique_trials = np.unique(trial_ids)
    trial_labels = {tid: y[trial_ids == tid][0] for tid in unique_trials}
    by_class = {}
    for tid, lbl in trial_labels.items():
        by_class.setdefault(lbl, []).append(tid)

    class_folds = {}
    for lbl, tids in by_class.items():
        tids = np.array(tids)
        rng.shuffle(tids)
        class_folds[lbl] = np.array_split(tids, n_folds)

    for fold_i in range(n_folds):
        test_trials = set()
        for lbl in class_folds:
            test_trials.update(class_folds[lbl][fold_i].tolist())
        test_mask = np.array([tid in test_trials for tid in trial_ids])
        train_mask = ~test_mask
        yield train_mask, test_mask


def merge_fall_subtypes(y):
    """fall_forward/fall_backward/... -> fall, for the primary recall metric.
    Subtype-level breakdown is still reported separately."""
    return np.array(["fall" if str(lbl).startswith("fall") else lbl for lbl in y])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder containing windows.npz (a processed/<version>/ dir)")
    ap.add_argument("--out", default=None, help="where to save the result JSON (default: <data>/quick_check_result.json)")
    ap.add_argument("--n-folds", type=int, default=5,
                     help="trial-level folds (default 5; use fewer for small pilot data)")
    args = ap.parse_args()

    data_dir = Path(args.data)
    npz_path = data_dir / "windows.npz"
    if not npz_path.exists():
        print(f"[ERROR] {npz_path} not found")
        return

    npz = np.load(npz_path, allow_pickle=True)
    X, y = npz["X"], npz["y"]

    if "trial_id" not in npz:
        print("[WARN] no trial_id found in this windows.npz (older pipeline output) -- "
              "falling back to a random window-level split. This risks leakage from "
              "overlapping windows and will likely give an optimistic score. Re-run "
              "the pipeline to get trial_id tracking before trusting this result.")
        trial_ids = np.arange(len(y))
    else:
        trial_ids = npz["trial_id"]

    n_trials = len(np.unique(trial_ids))
    print(f"Loaded {X.shape[0]} windows from {n_trials} trials, shape {X.shape[1:]}")
    print(f"Class counts (windows): {dict(zip(*np.unique(y, return_counts=True)))}")

    if len(set(y)) < 2:
        print("[QUICK-CHECK] skipped -- need at least 2 classes")
        return

    y_merged = merge_fall_subtypes(y)
    if n_trials < args.n_folds * len(set(y_merged)):
        print(f"[WARN] only {n_trials} trials for {args.n_folds} folds x "
              f"{len(set(y_merged))} classes -- folds will be thin. Fine for a "
              f"pilot check, not for a real version-comparison decision.\n")

    X_flat = X.reshape(X.shape[0], -1)  # flatten [150,k] per window
    fold_results = []

    for fold_i, (train_mask, test_mask) in enumerate(
            trial_level_kfold(trial_ids, y_merged, n_folds=args.n_folds)):
        X_tr, X_te = X_flat[train_mask], X_flat[test_mask]
        y_tr, y_te = y_merged[train_mask], y_merged[test_mask]

        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)

        acc = accuracy_score(y_te, preds)
        fall_recall = recall_score(y_te, preds, pos_label="fall") if "fall" in set(y_te) else None
        report = classification_report(y_te, preds, output_dict=True, zero_division=0)

        print(f"Fold {fold_i+1}/{args.n_folds}: accuracy={acc:.3f}  "
              f"fall_recall={fall_recall if fall_recall is None else round(fall_recall,3)}  "
              f"(train={train_mask.sum()}, test={test_mask.sum()} windows)")

        fold_results.append({
            "accuracy": float(acc),
            "fall_recall": float(fall_recall) if fall_recall is not None else None,
            "per_class": {k: v for k, v in report.items() if isinstance(v, dict)},
        })

    accs    = [r["accuracy"] for r in fold_results]
    recalls = [r["fall_recall"] for r in fold_results if r["fall_recall"] is not None]

    acc_mean, acc_std = float(np.mean(accs)), float(np.std(accs))
    recall_mean = float(np.mean(recalls)) if recalls else None
    recall_std  = float(np.std(recalls)) if recalls else None

    print(f"\n[QUICK-CHECK] accuracy={acc_mean:.3f} +/- {acc_std:.3f}")
    if recall_mean is not None:
        print(f"[QUICK-CHECK] fall-class recall={recall_mean:.3f} +/- {recall_std:.3f}  "
              f"(target: FNR <= 30% -> recall >= 0.70)")

    result = {
        "timestamp": datetime.now().isoformat(),
        "data_dir": str(data_dir),
        "n_windows": int(X.shape[0]), "n_trials": int(n_trials), "n_folds": args.n_folds,
        "accuracy_mean": acc_mean, "accuracy_std": acc_std,
        "fall_recall_mean": recall_mean, "fall_recall_std": recall_std,
        "fold_results": fold_results,
    }
    out_path = Path(args.out) if args.out else data_dir / "quick_check_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
