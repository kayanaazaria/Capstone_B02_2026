#!/usr/bin/env python3
"""
quick_check.py — Fast preprocessing sanity check (trial-level split)
========================================================================
Capstone Fall Detection DTETI UGM 2026 | B-02 | P2

Loads a preprocessing pipeline version's PRE-selection checkpoint
(shared_filtered/filtered_windows.npz -- [150,56], no PCA applied yet) and
runs a cheap logistic regression as a proxy: does this preprocessing config
produce separable classes? This is NOT the real evaluation -- that's the
1D-CNN+GRU. It's a fast gate to catch obviously bad preprocessing choices
before spending time on a full training run.

IMPORTANT: PCA + StandardScaler are fit FRESH inside each fold, on that
fold's training trials only, then applied to that fold's test trials.
windows.npz (the pipeline's OTHER output) has PCA/scaler fit on the ENTIRE
dataset -- correct for a final production artifact once a version is
locked, but NOT valid for evaluation: fitting on everything before any
split leaks each test trial's own statistics into the transform it's later
scored with. This script exists specifically to avoid that -- mirrors how
run_comparison.py already fits each feature-selection candidate fold-
internally.

Splits by TRIAL, not by window. With 1.5s windows at 0.25s stride (83%
overlap), consecutive windows from the same trial are near-duplicates --
a random window-level split lets near-identical windows land in both train
and test, which inflates the score without meaning anything. Splitting by
trial_id (saved by preprocess_pipeline_v1.py) avoids that.

Usage:
    python quick_check.py --data ./processed/v1/shared_filtered
    python quick_check.py --data ./processed/v1_1/shared_filtered --out ./quick_check_results/v1_1.json
"""

import argparse
import json
from pathlib import Path
from datetime import datetime

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, recall_score, accuracy_score


def trial_level_kfold(trial_ids, y, n_folds=5, seed=42, strat=None):
    """Yields (train_mask, test_mask) for n_folds trial-level folds, stratified
    by class. Same logic as run_comparison.py's version, kept identical on
    purpose so ablation-series results and feature-selection results are
    directly comparable. strat (optional, per window): stratify trials on
    strat[trial_ids == tid][0] instead of y (e.g. the folder class of
    similarity-relabeled trials, which may mix labels)."""
    rng = np.random.RandomState(seed)
    unique_trials = np.unique(trial_ids)
    lab = y if strat is None else strat
    trial_labels = {tid: lab[trial_ids == tid][0] for tid in unique_trials}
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


def to_binary(y):
    """TRUE binary fall/nonfall -- unlike merge_fall_subtypes, this collapses
    every non-fall label into one 'nonfall' class too. This is what actually
    matches the deployed model's binary decision -- merge_fall_subtypes alone
    still leaves bend/sit_down/sit_stand/squat_down/squat_stand/static/walk
    as 7 SEPARATE classes, which is a much harder multi-class problem, not
    what you want to evaluate against your real binary target."""
    merged = merge_fall_subtypes(y)
    return np.array(["fall" if lbl == "fall" else "nonfall" for lbl in merged])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                     help="shared_filtered/ dir (PRE-selection checkpoint) from preprocess_pipeline_v1.py")
    ap.add_argument("--out", default=None, help="where to save the result JSON (default: <data>/quick_check_result.json)")
    ap.add_argument("--k", type=int, default=None,
                     help="PCA components (default: shared config K)")
    ap.add_argument("--n-folds", type=int, default=5,
                     help="trial-level folds (default 5; use fewer for small pilot data)")
    args = ap.parse_args()

    try:
        from feature_selection.config import K as DEFAULT_K
    except ImportError:
        DEFAULT_K = 12
    k = args.k if args.k is not None else DEFAULT_K

    data_dir = Path(args.data)
    npz_path = data_dir / "filtered_windows.npz"
    if not npz_path.exists():
        print(f"[ERROR] {npz_path} not found -- point --data at a shared_filtered/ "
              f"folder, not the top-level processed/<version>/ folder")
        return

    npz = np.load(npz_path, allow_pickle=True)
    X, y = npz["X"], npz["y"]  # X: [N,150,56], PRE-selection

    if "trial_id" not in npz:
        print("[WARN] no trial_id found -- falling back to a random window-level "
              "split. This risks leakage from overlapping windows. Re-run the "
              "pipeline to get trial_id tracking before trusting this result.")
        trial_ids = np.arange(len(y))
    else:
        trial_ids = npz["trial_id"]

    n_trials = len(np.unique(trial_ids))
    print(f"Loaded {X.shape[0]} windows from {n_trials} trials, shape {X.shape[1:]} (pre-PCA)")
    print(f"Class counts (windows): {dict(zip(*np.unique(y, return_counts=True)))}")

    if len(set(y)) < 2:
        print("[QUICK-CHECK] skipped -- need at least 2 classes")
        return

    y_merged = to_binary(y)
    y_subclass = merge_fall_subtypes(y)  # keeps fall subtypes merged but ADL classes separate -- for aggregate breakdown
    y_original = np.asarray(y).astype(str)  # preserves individual fall_* labels
    print(f"Evaluating as TRUE BINARY: fall vs nonfall "
          f"(nonfall collapses all {len(set(merge_fall_subtypes(y))) - 1} ADL classes into one)")
    if n_trials < args.n_folds * len(set(y_merged)):
        print(f"[WARN] only {n_trials} trials for {args.n_folds} folds x "
              f"{len(set(y_merged))} classes -- folds will be thin. Fine for a "
              f"pilot check, not for a real version-comparison decision.\n")

    fold_results = []
    subclass_predicted_fall = {}  # {subclass: [n_predicted_fall, n_total]} accumulated across folds
    fall_subtype_predicted_fall = {}  # {fall_* subtype: [n_predicted_fall, n_total]}

    # Similarity-relabeled data: stratify folds on the recording's folder class
    strat = to_binary(npz["trial_class"]) if "trial_class" in npz.files else None

    for fold_i, (train_mask, test_mask) in enumerate(
            trial_level_kfold(trial_ids, y_merged, n_folds=args.n_folds, strat=strat)):
        X_tr_raw, X_te_raw = X[train_mask], X[test_mask]
        y_tr, y_te = y_merged[train_mask], y_merged[test_mask]
        y_te_subclass = y_subclass[test_mask]
        y_te_original = y_original[test_mask]

        # Fit PCA + StandardScaler on THIS FOLD'S TRAINING TRIALS ONLY --
        # the fix for the leakage this script used to have.
        N_tr, T, C = X_tr_raw.shape
        pca = PCA(n_components=k)
        pca.fit(X_tr_raw.reshape(N_tr * T, C))

        def transform(X_raw):
            n, t, c = X_raw.shape
            return pca.transform(X_raw.reshape(n * t, c)).reshape(n, t, k)

        X_tr_pca, X_te_pca = transform(X_tr_raw), transform(X_te_raw)

        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr_pca.reshape(-1, k)).reshape(X_tr_pca.shape)
        X_te_scaled = scaler.transform(X_te_pca.reshape(-1, k)).reshape(X_te_pca.shape)

        X_tr_flat = X_tr_scaled.reshape(len(X_tr_scaled), -1)
        X_te_flat = X_te_scaled.reshape(len(X_te_scaled), -1)

        clf = LogisticRegression(max_iter=1000, class_weight="balanced")
        clf.fit(X_tr_flat, y_tr)
        preds = clf.predict(X_te_flat)

        acc = accuracy_score(y_te, preds)
        fall_recall = recall_score(y_te, preds, pos_label="fall") if "fall" in set(y_te) else None
        report = classification_report(y_te, preds, output_dict=True, zero_division=0)

        print(f"Fold {fold_i+1}/{args.n_folds}: accuracy={acc:.3f}  "
              f"fall_recall={fall_recall if fall_recall is None else round(fall_recall,3)}  "
              f"(train={train_mask.sum()}, test={test_mask.sum()} windows)")

        fold_results.append({
            "accuracy": float(acc),
            "fall_recall": float(fall_recall) if fall_recall is not None else None,
            "per_class": {k2: v for k2, v in report.items() if isinstance(v, dict)},
        })

        # Per-subclass predicted-as-fall breakdown -- accumulate across folds
        for subclass, original_label, pred in zip(y_te_subclass, y_te_original, preds):
            entry = subclass_predicted_fall.setdefault(subclass, [0, 0])
            entry[1] += 1
            if pred == "fall":
                entry[0] += 1
            if original_label.startswith("fall_"):
                subtype_entry = fall_subtype_predicted_fall.setdefault(original_label, [0, 0])
                subtype_entry[1] += 1
                if pred == "fall":
                    subtype_entry[0] += 1

    accs    = [r["accuracy"] for r in fold_results]
    recalls = [r["fall_recall"] for r in fold_results if r["fall_recall"] is not None]

    acc_mean, acc_std = float(np.mean(accs)), float(np.std(accs))
    recall_mean = float(np.mean(recalls)) if recalls else None
    recall_std  = float(np.std(recalls)) if recalls else None

    print(f"\n[QUICK-CHECK] accuracy={acc_mean:.3f} +/- {acc_std:.3f}")
    if recall_mean is not None:
        print(f"[QUICK-CHECK] fall-class recall={recall_mean:.3f} +/- {recall_std:.3f}  "
              f"(target: FNR <= 30% -> recall >= 0.70)")

    # Per-subclass confusion breakdown -- which specific activities get
    # mistaken for a fall most often. A nonfall subclass with a high rate
    # here (e.g. sit_down, squat_down) means the classifier is genuinely
    # struggling to distinguish that motion from a real fall -- worth
    # knowing beyond the aggregate binary recall number.
    print(f"\n=== Predicted-as-fall rate by TRUE activity (aggregated across folds) ===")
    breakdown = {}
    for subclass, (n_fall, n_total) in sorted(
            subclass_predicted_fall.items(), key=lambda kv: kv[1][0]/kv[1][1], reverse=True):
        rate = n_fall / n_total if n_total else 0.0
        tag = "  <- this IS fall (should be high)" if subclass == "fall" else ""
        print(f"  {subclass:15s} {rate:.3f}  ({n_fall}/{n_total}){tag}")
        breakdown[subclass] = {"predicted_fall_rate": rate, "n_fall": n_fall, "n_total": n_total}

    print(f"\n=== Predicted-as-fall rate by TRUE fall subtype ===")
    fall_subtype_breakdown = {}
    for subtype, (n_fall, n_total) in sorted(
            fall_subtype_predicted_fall.items(), key=lambda kv: kv[1][0]/kv[1][1], reverse=True):
        rate = n_fall / n_total if n_total else 0.0
        print(f"  {subtype:15s} {rate:.3f}  ({n_fall}/{n_total})")
        fall_subtype_breakdown[subtype] = {
            "predicted_fall_rate": rate,
            "n_predicted_fall": n_fall,
            "n_total": n_total,
        }

    result = {
        "timestamp": datetime.now().isoformat(),
        "data_dir": str(data_dir), "k": k,
        "n_windows": int(X.shape[0]), "n_trials": int(n_trials), "n_folds": args.n_folds,
        "accuracy_mean": acc_mean, "accuracy_std": acc_std,
        "fall_recall_mean": recall_mean, "fall_recall_std": recall_std,
        "predicted_fall_rate_by_subclass": breakdown,
        "predicted_fall_rate_by_fall_subtype": fall_subtype_breakdown,
        "fold_results": fold_results,
    }
    out_path = Path(args.out) if args.out else data_dir / "quick_check_result.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()