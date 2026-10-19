"""Nested, trial-grouped cross-validation for the SVM fall classifier.

Why this exists: picking a model + threshold on ONE small validation split
overfits that split -- a validation win there may not survive on the held-out
test set. This script instead estimates performance with NESTED cross-validation
so the reported numbers reflect how the SVM generalises across different
held-out trial groups, not one lucky split.

Design (mirrors ml_model/cross_validate.py's trial grouping so SVM and CNN-GRU
are judged the same way):

  * All windows from one trial stay together (no trial leakage). A trial is
    labelled 'fall' when any of its retained windows is positive.
  * OUTER StratifiedKFold over trials gives an honest generalisation estimate.
  * For each outer training fold we run an INNER StratifiedKFold over its
    trials to choose (kernel, C, gamma) and a probability threshold. The
    objective matches the stated goal: among hyper-parameters whose mean inner
    validation fall-recall >= --target-recall, pick the one with the fewest
    mean inner false positives. The threshold is chosen the same way on the
    pooled inner-validation probabilities.
  * The chosen hyper-parameters are refit on the whole outer-training fold and
    evaluated ONCE on the untouched outer-test fold at the chosen threshold.
  * Results are averaged across outer folds, so FP/FN come with a spread.

Features and Platt calibration are the exact ones the deployed NumPy model and
train_export_svm.py use, so the operating point studied here is reproducible on
the Pi.

Example (from repo root):
  python -m ml_classical.cross_validate_svm --target-recall 0.90
  python -m ml_classical.cross_validate_svm --target-recall 0.90 --outer-folds 5 --inner-folds 4
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from live_continuous.features import FEATURE_COUNT, extract_features_batch
from ml_classical.train_export_svm import (
    REPO_ROOT,
    _classification_metrics,
    _fit_platt,
)

# config.DATA_PATH is the single source of truth for which dataset is current.
sys.path.insert(0, str(REPO_ROOT / "ml_model"))
from config import DATA_PATH  # type: ignore  # noqa: E402


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def load_windows(path: Path):
    """Load unscaled windows, binary labels, and trial ids; drop ambiguous."""
    with np.load(path, allow_pickle=True) as data:
        required = {"X", "y_binary", "trial_id"}
        if not required.issubset(data.files):
            raise ValueError(f"{path} must contain {sorted(required)}")
        X = data["X"].astype(np.float64)
        y = data["y_binary"].astype(np.int64)
        trial_id = data["trial_id"].astype(np.int64)
    if not (len(X) == len(y) == len(trial_id)):
        raise ValueError("X, y_binary, and trial_id length mismatch")
    keep = y != -1
    excluded = int((~keep).sum())
    X, y, trial_id = X[keep], y[keep], trial_id[keep]
    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("NaN/Inf in windows")
    return X, y, trial_id, excluded


def _parse_gamma(kernel: str, g):
    if kernel == "linear":
        return "scale"
    try:
        return float(g)
    except (TypeError, ValueError):
        return g


def _fit_calibrated(kernel, C, gamma, Fs_tr, y_tr, Fs_cal, y_cal):
    """Fit an SVC and Platt A/B on train+cal decisions; return (svc, a, b)."""
    svc = SVC(kernel=kernel, C=C, gamma=gamma, class_weight="balanced",
              probability=False, random_state=2026)
    svc.fit(Fs_tr, y_tr)
    a, b = _fit_platt(
        np.concatenate([svc.decision_function(Fs_tr), svc.decision_function(Fs_cal)]),
        np.concatenate([y_tr, y_cal]).astype(np.float64),
    )
    return svc, a, b


def _best_threshold(prob, y, target_recall):
    """Smallest-FP threshold reaching target recall; None if unreachable."""
    y = np.asarray(y).astype(np.int64)
    best = None
    for thr in np.unique(prob):
        m = _classification_metrics((prob >= thr).astype(np.int64), y)
        if m["fall_recall"] >= target_recall:
            if best is None or m["fp"] < best[1]["fp"] or (
                m["fp"] == best[1]["fp"] and m["fall_recall"] > best[1]["fall_recall"]
            ):
                best = (float(thr), m)
    return best


def inner_select(X_tr_windows, y_tr, trials_tr, grid, args):
    """Choose (kernel, C, gamma, threshold) by inner trial-grouped CV.

    Returns the winning hyper-parameters plus the mean inner-validation FP and
    recall at the chosen operating point.
    """
    unique = np.unique(trials_tr)
    trial_lbl = np.array([y_tr[trials_tr == t].max() for t in unique])
    inner = StratifiedKFold(n_splits=args.inner_folds, shuffle=True,
                            random_state=args.split_seed)

    # Pre-extract features once; scale inside each inner fold on its train only.
    F_all = extract_features_batch(X_tr_windows)

    scored = []
    for (kernel, C, gamma) in grid:
        fold_fp, fold_recall, fold_thr = [], [], []
        feasible = True
        for inner_tr_idx, inner_va_idx in inner.split(unique, trial_lbl):
            tr_trials = unique[inner_tr_idx]
            va_trials = unique[inner_va_idx]
            tr_mask = np.isin(trials_tr, tr_trials)
            va_mask = np.isin(trials_tr, va_trials)
            scaler = StandardScaler().fit(F_all[tr_mask])
            Fs_tr = scaler.transform(F_all[tr_mask])
            Fs_va = scaler.transform(F_all[va_mask])
            svc, a, b = _fit_calibrated(kernel, C, gamma, Fs_tr, y_tr[tr_mask],
                                        Fs_va, y_tr[va_mask])
            va_prob = _sigmoid(a * svc.decision_function(Fs_va) + b)
            picked = _best_threshold(va_prob, y_tr[va_mask], args.target_recall)
            if picked is None:
                feasible = False
                break
            thr, m = picked
            fold_fp.append(m["fp"])
            fold_recall.append(m["fall_recall"])
            fold_thr.append(thr)
        if not feasible:
            continue
        scored.append({
            "kernel": kernel, "C": C,
            "gamma": gamma if isinstance(gamma, str) else float(gamma),
            "mean_val_fp": float(np.mean(fold_fp)),
            "mean_val_recall": float(np.mean(fold_recall)),
            "mean_threshold": float(np.mean(fold_thr)),
        })
    if not scored:
        return None
    # Fewest mean inner FPs, ties by higher mean recall.
    return min(scored, key=lambda s: (s["mean_val_fp"], -s["mean_val_recall"]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(DATA_PATH),
                        help="filtered_windows.npz (default: config.DATA_PATH)")
    parser.add_argument("--target-recall", type=float, default=0.90)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=4)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--kernels", nargs="+", default=["rbf", "linear"])
    parser.add_argument("--C-grid", nargs="+", type=float,
                        default=[0.5, 1.0, 2.0, 5.0, 10.0, 50.0])
    parser.add_argument("--gamma-grid", nargs="+",
                        default=["scale", "0.0005", "0.001", "0.002"])
    parser.add_argument("--output", type=Path,
                        default=REPO_ROOT / "ml_classical" / "experiments_svm")
    args = parser.parse_args()

    X, y, trial_id, excluded = load_windows(args.data)
    unique = np.unique(trial_id)
    trial_lbl = np.array([y[trial_id == t].max() for t in unique])
    print(f"[INFO] {len(X)} windows, {len(unique)} trials "
          f"({int(trial_lbl.sum())} fall / {int((trial_lbl == 0).sum())} non-fall), "
          f"{excluded} ambiguous excluded")
    print(f"[INFO] Target recall >= {args.target_recall}; "
          f"outer={args.outer_folds} inner={args.inner_folds} folds")

    grid = []
    for kernel in args.kernels:
        gammas = args.gamma_grid if kernel == "rbf" else ["scale"]
        seen = set()
        for g in gammas:
            gamma = _parse_gamma(kernel, g)
            tag = gamma if isinstance(gamma, str) else round(float(gamma), 8)
            if (kernel, tag) in seen:
                continue
            seen.add((kernel, tag))
            for C in args.C_grid:
                grid.append((kernel, C, gamma))
    print(f"[INFO] Grid has {len(grid)} (kernel, C, gamma) combinations")

    outer = StratifiedKFold(n_splits=args.outer_folds, shuffle=True,
                            random_state=args.split_seed)
    outer_results = []
    for fold_i, (tr_idx, te_idx) in enumerate(outer.split(unique, trial_lbl), start=1):
        tr_trials, te_trials = unique[tr_idx], unique[te_idx]
        tr_mask = np.isin(trial_id, tr_trials)
        te_mask = np.isin(trial_id, te_trials)

        choice = inner_select(X[tr_mask], y[tr_mask], trial_id[tr_mask], grid, args)
        if choice is None:
            print(f"[Fold {fold_i}] no hyper-parameter reached target recall in inner CV; skipped")
            continue

        # Refit on the whole outer-train fold, evaluate once on outer-test.
        F_tr = extract_features_batch(X[tr_mask])
        F_te = extract_features_batch(X[te_mask])
        scaler = StandardScaler().fit(F_tr)
        Fs_tr, Fs_te = scaler.transform(F_tr), scaler.transform(F_te)
        gamma = _parse_gamma(choice["kernel"], str(choice["gamma"]))
        svc, a, b = _fit_calibrated(choice["kernel"], choice["C"], gamma,
                                    Fs_tr, y[tr_mask], Fs_tr, y[tr_mask])
        te_prob = _sigmoid(a * svc.decision_function(Fs_te) + b)
        thr = choice["mean_threshold"]
        te_metrics = _classification_metrics((te_prob >= thr).astype(np.int64), y[te_mask])
        outer_results.append({
            "fold": fold_i,
            "chosen": choice,
            "applied_threshold": thr,
            "test": te_metrics,
            "test_trials": int(len(te_trials)),
        })
        print(f"[Fold {fold_i}] pick {choice['kernel']} C={choice['C']} "
              f"gamma={choice['gamma']} thr={thr:.3f} | "
              f"TEST recall={te_metrics['fall_recall']:.3f} FP={te_metrics['fp']} "
              f"FN={te_metrics['fn']} prec={te_metrics['fall_precision']:.3f} "
              f"f1={te_metrics['fall_f1']:.3f} acc={te_metrics['accuracy']:.3f}")

    if not outer_results:
        print("[FAIL] No outer fold produced a feasible model. Lower --target-recall.")
        sys.exit(1)

    def _agg(field):
        vals = np.array([r["test"][field] for r in outer_results], dtype=float)
        return {"mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "values": vals.tolist()}

    summary = {
        "accuracy": _agg("accuracy"),
        "fall_recall": _agg("fall_recall"),
        "fall_precision": _agg("fall_precision"),
        "fall_f1": _agg("fall_f1"),
        "total_fp": int(sum(r["test"]["fp"] for r in outer_results)),
        "total_fn": int(sum(r["test"]["fn"] for r in outer_results)),
        "total_tp": int(sum(r["test"]["tp"] for r in outer_results)),
        "total_tn": int(sum(r["test"]["tn"] for r in outer_results)),
    }

    print("\n=== NESTED CV SUMMARY (across outer test folds) ===")
    print(f"  recall    {summary['fall_recall']['mean']:.3f} +/- {summary['fall_recall']['std']:.3f}")
    print(f"  precision {summary['fall_precision']['mean']:.3f} +/- {summary['fall_precision']['std']:.3f}")
    print(f"  f1        {summary['fall_f1']['mean']:.3f} +/- {summary['fall_f1']['std']:.3f}")
    print(f"  accuracy  {summary['accuracy']['mean']:.3f} +/- {summary['accuracy']['std']:.3f}")
    print(f"  pooled over all test folds: TP={summary['total_tp']} FN={summary['total_fn']} "
          f"FP={summary['total_fp']} TN={summary['total_tn']}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.output / f"nested_{args.outer_folds}x{args.inner_folds}fold_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "data": str(args.data),
        "target_recall": args.target_recall,
        "outer_folds": args.outer_folds,
        "inner_folds": args.inner_folds,
        "split_seed": args.split_seed,
        "grid_size": len(grid),
        "feature_count": int(FEATURE_COUNT),
        "design": "nested trial-grouped CV; hyper-params + threshold chosen on "
                  "inner folds, evaluated once per outer test fold",
        "selection_rule": f"fewest mean inner FP among candidates with mean inner "
                          f"recall >= {args.target_recall}",
        "outer_folds_detail": outer_results,
        "summary": summary,
    }
    out_path = run_dir / "results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved nested CV results to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
