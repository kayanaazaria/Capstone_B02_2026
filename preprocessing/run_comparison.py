#!/usr/bin/env python3
"""
run_comparison.py — Fair feature-selection bake-off
========================================================================
Capstone Fall Detection DTETI UGM 2026 | B-02 | P1 + P2

Loads the SAME filtered-windows checkpoint and the SAME fixed trial-level
split for every candidate method, so the only thing that differs between
runs is the selector itself. Everyone's method gets added to REGISTRY
below (import it, give it a name) -- run once, get a comparable table.

Usage:
    python run_comparison.py --data ./processed/v1/shared_filtered
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, recall_score, precision_score,
                              f1_score, confusion_matrix, classification_report)

from feature_selection.p2_methods.pca import PCASelector
from feature_selection.p1_methods.mutual_information import MutualInfoSelector
from feature_selection.p1_methods.rfe import RFESelector
from feature_selection.p1_methods.random_forest import RandomForestSelector
from feature_selection.p2_methods.ica import ICASelector
from feature_selection.p2_methods.manual_variance import ManualVarianceSelector
from feature_selection.config import K

# ── Register every candidate here (P1's 3 + P2's 3) ─────────
REGISTRY = {
    "pca":               lambda k: PCASelector(k=k),           # P2 -- extraction, unsupervised
    "ica":               lambda k: ICASelector(k=k),            # P2 -- extraction, unsupervised
    "manual_variance":   lambda k: ManualVarianceSelector(k=k), # P2 -- selection, unsupervised heuristic
    "mutual_information": lambda k: MutualInfoSelector(k=k),    # P1 -- selection, supervised
    "rfe":               lambda k: RFESelector(k=k),            # P1 -- selection, supervised
    "random_forest":     lambda k: RandomForestSelector(k=k),   # P1 -- selection, supervised
}


def trial_level_kfold(trial_ids, y, n_folds=5, seed=42, strat=None):
    """Yields (train_mask, test_mask) for n_folds trial-level folds, stratified
    by class so every fold gets a proportional share of each class's trials.
    Same split reused across every method (see main loop) -- paired comparison,
    not independently-noisy single splits per method. strat (optional, per
    window): stratify trials on strat[trial_ids == tid][0] instead of y."""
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


def trial_level_split(trial_ids, y, test_size=0.3, seed=42, strat=None):
    """Same logic as quick_check.py -- kept identical on purpose so results
    are directly comparable to your main pipeline's quick-check numbers.
    strat: optional per-window stratification array (see trial_level_kfold)."""
    rng = np.random.RandomState(seed)
    unique_trials = np.unique(trial_ids)
    lab = y if strat is None else strat
    trial_labels = {tid: lab[trial_ids == tid][0] for tid in unique_trials}
    by_class = {}
    for tid, lbl in trial_labels.items():
        by_class.setdefault(lbl, []).append(tid)
    train_trials, test_trials = [], []
    for lbl, tids in by_class.items():
        tids = np.array(tids); rng.shuffle(tids)
        n_test = max(1, int(round(len(tids) * test_size)))
        test_trials.extend(tids[:n_test]); train_trials.extend(tids[n_test:])
    train_mask = np.isin(trial_ids, train_trials)
    test_mask  = np.isin(trial_ids, test_trials)
    return train_mask, test_mask


def merge_fall_subtypes(y):
    return np.array(["fall" if str(l).startswith("fall") else l for l in y])


def to_binary(y):
    """TRUE binary fall/nonfall -- collapses every non-fall label into one
    'nonfall' class too, matching quick_check.py's fix. merge_fall_subtypes
    alone still leaves each ADL class separate, a harder multi-class problem
    that doesn't match the deployed model's binary decision."""
    merged = merge_fall_subtypes(y)
    return np.array(["fall" if l == "fall" else "nonfall" for l in merged])


def evaluate_method(name, selector, X_tr, y_tr, X_te, y_te):
    t0 = time.time()
    selector.fit(X_tr, y_tr)
    fit_time = time.time() - t0

    Xk_tr = np.stack([selector.transform(w) for w in X_tr])
    Xk_te = np.stack([selector.transform(w) for w in X_te])

    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(Xk_tr.reshape(len(Xk_tr), -1), y_tr)
    preds = clf.predict(Xk_te.reshape(len(Xk_te), -1))

    result = {
        "method": name, "fit_time_sec": round(fit_time, 3),
        "accuracy": float(accuracy_score(y_te, preds)),
        "macro_f1": float(f1_score(y_te, preds, average="macro", zero_division=0)),
    }
    if "fall" in set(y_te):
        result["fall_recall"]    = float(recall_score(y_te, preds, pos_label="fall"))
        result["fall_precision"] = float(precision_score(y_te, preds, pos_label="fall", zero_division=0))
        result["fall_f1"]        = float(f1_score(y_te, preds, pos_label="fall", zero_division=0))
    result["confusion_matrix"] = confusion_matrix(y_te, preds).tolist()
    result["labels"] = sorted(set(y_te) | set(preds))
    result["per_class"] = classification_report(y_te, preds, output_dict=True, zero_division=0)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="shared_filtered/ dir from preprocess_pipeline_v1.py")
    ap.add_argument("--k", type=int, default=K)
    ap.add_argument("--n-folds", type=int, default=5,
                     help="trial-level folds (default 5; use fewer for small pilot data)")
    ap.add_argument("--out", default="./comparison_results/results.json")
    args = ap.parse_args()

    npz = np.load(Path(args.data) / "filtered_windows.npz", allow_pickle=True)
    X, y, trial_ids = npz["X"], to_binary(npz["y"]), npz["trial_id"]
    print("Evaluating as TRUE BINARY: fall vs nonfall")
    n_trials = len(np.unique(trial_ids))
    print(f"Loaded {X.shape[0]} windows, {n_trials} trials, {args.n_folds}-fold "
          f"trial-level cross-validation\n")
    if n_trials < args.n_folds * len(set(y)):
        print(f"[WARN] only {n_trials} trials for {args.n_folds} folds x "
              f"{len(set(y))} classes -- folds will be very thin. This is fine "
              f"for a pilot mechanism check, NOT for a real winner decision.\n")

    # Similarity-relabeled data: stratify folds on the recording's folder class
    strat = to_binary(npz["trial_class"]) if "trial_class" in npz.files else None

    fold_masks = list(trial_level_kfold(trial_ids, y, n_folds=args.n_folds, strat=strat))

    per_method_folds = {name: [] for name in REGISTRY}
    for fold_i, (train_mask, test_mask) in enumerate(fold_masks):
        print(f"--- Fold {fold_i+1}/{args.n_folds} "
              f"({train_mask.sum()} train windows, {test_mask.sum()} test windows) ---")
        X_tr, y_tr = X[train_mask], y[train_mask]
        X_te, y_te = X[test_mask], y[test_mask]
        for name, make in REGISTRY.items():
            r = evaluate_method(name, make(args.k), X_tr, y_tr, X_te, y_te)
            per_method_folds[name].append(r)
            print(f"  [{name}] fall_recall={r.get('fall_recall','n/a')}  "
                  f"fall_precision={r.get('fall_precision','n/a')}  "
                  f"accuracy={r['accuracy']:.3f}")

    # ── Aggregate mean +/- std across folds per method ──────
    summary = []
    for name, fold_results in per_method_folds.items():
        recalls    = [r.get("fall_recall") for r in fold_results if r.get("fall_recall") is not None]
        precisions = [r.get("fall_precision") for r in fold_results if r.get("fall_precision") is not None]
        accs       = [r["accuracy"] for r in fold_results]
        summary.append({
            "method": name,
            "fall_recall_mean": float(np.mean(recalls)) if recalls else None,
            "fall_recall_std":  float(np.std(recalls)) if recalls else None,
            "fall_precision_mean": float(np.mean(precisions)) if precisions else None,
            "fall_precision_std":  float(np.std(precisions)) if precisions else None,
            "accuracy_mean": float(np.mean(accs)),
            "accuracy_std":  float(np.std(accs)),
            "fold_results": fold_results,
        })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[SAVED] {out_path}")

    print(f"\n=== Summary across {args.n_folds} folds (sorted by mean fall_recall) ===")
    ranked = sorted(summary, key=lambda r: r["fall_recall_mean"] or 0, reverse=True)
    for r in ranked:
        rm, rs = r["fall_recall_mean"], r["fall_recall_std"]
        pm, ps = r["fall_precision_mean"], r["fall_precision_std"]
        print(f"  {r['method']:20s} fall_recall={rm:.3f}+/-{rs:.3f}  "
              f"fall_precision={pm:.3f}+/-{ps:.3f}  "
              f"accuracy={r['accuracy_mean']:.3f}+/-{r['accuracy_std']:.3f}")
    print("\nNote: a method whose mean is only marginally higher than another's, "
          "with overlapping std ranges, isn't a confident winner -- treat close "
          "results as a shortlist, not a single answer, until real data narrows it.")


if __name__ == "__main__":
    main()