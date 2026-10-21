"""Train the SVM fall classifier on the fixed split and REPORT its performance.

This is the "see how the SVM does" step that sits between cross_validate_svm.py
(nested-CV estimate, no saved model) and train_export_svm.py (produces the
deployable artifact in live_continuous/artifacts). It trains ONE configuration
on the same fixed per-trial split the CNN-GRU and train_export_svm.py use, scores
val + test, and writes a report to ml_classical/experiments_svm/<run>/ --
WITHOUT ever touching live_continuous/. Use it to decide whether a config is
worth exporting; once you are happy, run train_export_svm.py to deploy it.

All settings live in ml_classical/config_svm.py, so the normal way to run is
simply (from the repo root):

    python ml_classical/train_eval_svm.py

CLI flags override the config for one-off runs, e.g.:

    python ml_classical/train_eval_svm.py --kernel linear --C 2.0
    python ml_classical/train_eval_svm.py --experiment ml_model/experiments/<dir>

The feature extraction and Platt calibration are the exact ones the deployed
NumPy model and train_export_svm.py use, so the operating point reported here is
the one a later export would reproduce on the Pi.

HEADLINE precision vs single-split precision
--------------------------------------------
This script trains on ONE fixed train/val/test split, so its single-split
precision is a single noisy draw and is NOT comparable to cross_validate_svm.py
(nested-CV precision ~0.91) or compare_classical_ml.py's svm_rbf (~0.88), which
both average over held-out trial folds. On the current split the single-split
precision caps near 0.66 at ANY threshold, so no threshold tweak can match the
siblings honestly -- the gap is a protocol difference, not a worse model.

So, by default (config_svm.CROSSVAL=True), this script ALSO runs a trial-grouped
cross-validation for the SAME single config and reports THAT precision as the
headline. It reuses cross_validate_svm.py's helpers (same trial grouping,
StratifiedKFold, feature extractor, Platt calibration and per-fold recall-driven
threshold), so the cross-validated precision lines up with the sibling scripts.
The single fixed-split metrics are still printed, clearly labelled diagnostic,
because that fixed split is the exact operating point a later export deploys.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

# Allow `python ml_classical/train_eval_svm.py` (no -m): put the repo root on
# sys.path so `ml_classical`, `live_continuous` and `ml_model` import cleanly.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from live_continuous.features import FEATURE_COUNT, extract_features_batch
from ml_classical import config_svm as cfg
from ml_classical.train_export_svm import (
    _classification_metrics,
    _parse_gamma,
    train_svm,
)
# Reuse the EXACT trial-grouped CV building blocks the nested-CV script uses, so
# the cross-validated precision reported below is produced by the same code path
# and cannot drift from cross_validate_svm.py's numbers.
from ml_classical.cross_validate_svm import (
    _best_threshold,
    _fit_calibrated,
    _sigmoid,
    load_windows,
)


def _metrics_at_threshold(probs: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    """Fall-class confusion counts and metrics at a probability threshold."""
    pred = (probs >= threshold).astype(np.int64)
    m = _classification_metrics(pred, y)
    tp, fn = m["tp"], m["fn"]
    m["fall_fnr"] = round(fn / (tp + fn), 4) if (tp + fn) else 0.0
    m["threshold"] = round(float(threshold), 4)
    return m


def _best_threshold_for_recall(probs: np.ndarray, y: np.ndarray, target_recall: float):
    """Smallest-FP threshold whose fall-recall >= target_recall, or None."""
    y = np.asarray(y).astype(np.int64)
    best = None
    for thr in np.unique(probs):
        m = _metrics_at_threshold(probs, y, float(thr))
        if m["fall_recall"] >= target_recall:
            if best is None or m["fp"] < best[1]["fp"] or (
                m["fp"] == best[1]["fp"] and m["fall_recall"] > best[1]["fall_recall"]
            ):
                best = (float(thr), m)
    return best


def _print_metrics_row(label: str, m: dict) -> None:
    print(
        f"[{label:<4}] thr={m['threshold']:.2f}  "
        f"TP={m['tp']:<4d} FN={m['fn']:<4d} FP={m['fp']:<4d} TN={m['tn']:<4d}  "
        f"recall={m['fall_recall']:.3f} FNR={m['fall_fnr']:.3f} "
        f"prec={m['fall_precision']:.3f} F1={m['fall_f1']:.3f}"
    )


def crossval_fixed_config(kernel, C, gamma, class_weight, target_recall,
                          data_path, n_folds=5, inner_folds=4, split_seed=42):
    """Trial-grouped CV precision for THIS fixed (kernel, C, gamma) config.

    The single fixed train/val/test split that train_svm() scores is one draw:
    its precision swings with that one split and is NOT comparable to
    cross_validate_svm.py's nested-CV estimate (precision ~0.91) or
    compare_classical_ml.py's 5-fold number (~0.88), which both average over
    held-out trial folds. This function reproduces that protocol -- identical
    trial grouping, StratifiedKFold, feature extractor and Platt calibration --
    but WITHOUT a hyper-parameter grid: it evaluates the one config set in
    config_svm.py. For each outer fold the threshold is chosen on an inner
    trial-grouped CV for recall >= target_recall (fewest FP), then applied once
    to the untouched outer-test fold. The returned precision is therefore an
    apples-to-apples sibling of the other two scripts' numbers.

    Returns a dict with per-fold detail, pooled confusion + precision, and the
    mean/std of each fall metric across outer folds, or None if the config
    never reaches target_recall in any inner CV.
    """
    X, y, trial_id, excluded = load_windows(data_path)
    unique = np.unique(trial_id)
    trial_lbl = np.array([y[trial_id == t].max() for t in unique])
    gamma = _parse_gamma(kernel, gamma)

    outer = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=split_seed)
    fold_rows = []
    for fold_i, (tr_idx, te_idx) in enumerate(outer.split(unique, trial_lbl), start=1):
        tr_trials, te_trials = unique[tr_idx], unique[te_idx]
        tr_mask = np.isin(trial_id, tr_trials)
        te_mask = np.isin(trial_id, te_trials)

        # Inner CV on the outer-train trials: pick the recall-driven threshold
        # for THIS config (one-point grid), averaged over inner folds.
        inner_unique = np.unique(trial_id[tr_mask])
        inner_lbl = np.array([y[trial_id == t].max() for t in inner_unique])
        inner = StratifiedKFold(n_splits=inner_folds, shuffle=True,
                                random_state=split_seed)
        F_tr_all = extract_features_batch(X[tr_mask])
        trials_tr = trial_id[tr_mask]
        y_tr = y[tr_mask]
        inner_thr = []
        feasible = True
        for in_tr_idx, in_va_idx in inner.split(inner_unique, inner_lbl):
            m_tr = np.isin(trials_tr, inner_unique[in_tr_idx])
            m_va = np.isin(trials_tr, inner_unique[in_va_idx])
            sc = StandardScaler().fit(F_tr_all[m_tr])
            svc, a, b = _fit_calibrated(kernel, C, gamma,
                                        sc.transform(F_tr_all[m_tr]), y_tr[m_tr],
                                        sc.transform(F_tr_all[m_va]), y_tr[m_va])
            va_prob = _sigmoid(a * svc.decision_function(sc.transform(F_tr_all[m_va])) + b)
            picked = _best_threshold(va_prob, y_tr[m_va], target_recall)
            if picked is None:
                feasible = False
                break
            inner_thr.append(picked[0])
        if not feasible:
            continue
        thr = float(np.mean(inner_thr))

        # Refit on the whole outer-train fold, evaluate once on outer-test.
        F_te = extract_features_batch(X[te_mask])
        scaler = StandardScaler().fit(F_tr_all)
        svc, a, b = _fit_calibrated(kernel, C, gamma,
                                    scaler.transform(F_tr_all), y_tr,
                                    scaler.transform(F_tr_all), y_tr)
        te_prob = _sigmoid(a * svc.decision_function(scaler.transform(F_te)) + b)
        te_m = _classification_metrics((te_prob >= thr).astype(np.int64), y[te_mask])
        te_m["threshold"] = round(thr, 4)
        te_m["fold"] = fold_i
        fold_rows.append(te_m)

    if not fold_rows:
        return None

    def _agg(field):
        vals = np.array([r[field] for r in fold_rows], dtype=float)
        return {"mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "values": vals.tolist()}

    tp = int(sum(r["tp"] for r in fold_rows))
    fp = int(sum(r["fp"] for r in fold_rows))
    fn = int(sum(r["fn"] for r in fold_rows))
    tn = int(sum(r["tn"] for r in fold_rows))
    pooled_precision = round(tp / (tp + fp), 4) if (tp + fp) else 0.0
    pooled_recall = round(tp / (tp + fn), 4) if (tp + fn) else 0.0
    return {
        "config": {"kernel": kernel, "C": C,
                   "gamma": gamma if isinstance(gamma, str) else float(gamma),
                   "class_weight": str(class_weight)},
        "n_folds": n_folds,
        "inner_folds": inner_folds,
        "split_seed": split_seed,
        "target_recall": target_recall,
        "excluded_ambiguous": excluded,
        "folds": fold_rows,
        "mean": {
            "fall_precision": _agg("fall_precision"),
            "fall_recall": _agg("fall_recall"),
            "fall_f1": _agg("fall_f1"),
            "accuracy": _agg("accuracy"),
        },
        "pooled": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                   "fall_precision": pooled_precision,
                   "fall_recall": pooled_recall},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=None,
                        help="ml_model experiment dir with v1_split.npz + v1_scaler.joblib "
                             "(default: config_svm.EXPERIMENT_DIR or latest CNN-GRU experiment)")
    parser.add_argument("--kernel", choices=["linear", "rbf"], default=cfg.KERNEL)
    parser.add_argument("--C", type=float, default=cfg.C)
    parser.add_argument("--gamma", default=cfg.GAMMA,
                        help="RBF gamma: 'scale', 'auto', or a float (ignored for linear)")
    parser.add_argument("--class-weight", default=cfg.CLASS_WEIGHT,
                        help="'balanced' or 'none'")
    parser.add_argument("--threshold", type=float, default=cfg.THRESHOLD,
                        help="Fixed probability threshold for the headline metrics")
    parser.add_argument("--target-recall", type=float, default=cfg.TARGET_RECALL)
    parser.add_argument("--find-threshold", dest="find_threshold",
                        action="store_true", default=cfg.FIND_THRESHOLD_FOR_RECALL,
                        help="Pick the threshold meeting --target-recall on validation")
    parser.add_argument("--no-find-threshold", dest="find_threshold",
                        action="store_false",
                        help="Disable the recall-driven threshold search")
    parser.add_argument("--sweep", dest="sweep", action="store_true",
                        default=cfg.SWEEP, help="Print a threshold sweep")
    parser.add_argument("--no-sweep", dest="sweep", action="store_false")
    parser.add_argument("--crossval", dest="crossval", action="store_true",
                        default=cfg.CROSSVAL,
                        help="Also report a trial-grouped CV precision for this "
                             "config (comparable to cross_validate_svm.py and "
                             "compare_classical_ml.py). This is the HEADLINE "
                             "precision; the single-split numbers are diagnostic.")
    parser.add_argument("--no-crossval", dest="crossval", action="store_false",
                        help="Skip the cross-validated precision report")
    parser.add_argument("--run-name", default=None,
                        help="Output folder name under experiments_svm "
                             "(default: <RUN_PREFIX>_<timestamp>)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    experiment = Path(args.experiment) if args.experiment else cfg.resolve_experiment_dir()

    print("=" * 78)
    print(">>> SVM TRAIN + EVALUATE (report only, no export)")
    print("=" * 78)
    print(f"[INFO] Experiment split : {experiment}")
    print(f"[INFO] Config           : kernel={args.kernel} C={args.C} "
          f"gamma={_parse_gamma(args.kernel, args.gamma)} class_weight={args.class_weight}")

    # SHARED training path -- identical to train_export_svm.py. Both scripts
    # call train_svm() so the model, scaler, Platt and probabilities can never
    # drift apart; only the output (report vs artifact) differs.
    trained = train_svm(
        experiment=experiment,
        kernel=args.kernel,
        C=args.C,
        gamma=args.gamma,
        class_weight=args.class_weight,
    )
    class_weight = trained["class_weight"]
    resolved_gamma = trained["resolved_gamma"]
    platt_a, platt_b = trained["platt_a"], trained["platt_b"]
    X_train, X_val, X_test = trained["X_train"], trained["X_val"], trained["X_test"]
    y_val, y_test = trained["y_val"], trained["y_test"]
    val_prob, test_prob = trained["val_prob"], trained["test_prob"]

    # --- Headline metrics at the fixed threshold ------------------------------
    print("-" * 78)
    print(f">>> Metrics at fixed threshold {args.threshold:.2f}")
    fixed = {
        "val": _metrics_at_threshold(val_prob, y_val, args.threshold),
        "test": _metrics_at_threshold(test_prob, y_test, args.threshold),
    }
    _print_metrics_row("VAL", fixed["val"])
    _print_metrics_row("TEST", fixed["test"])

    # --- Recall-driven operating point (chosen on validation) -----------------
    recommended = None
    if args.find_threshold:
        print("-" * 78)
        print(f">>> Threshold chosen on VALIDATION for recall >= {args.target_recall:.2f}")
        picked = _best_threshold_for_recall(val_prob, y_val, args.target_recall)
        if picked is None:
            print(f"[WARN] No threshold reaches recall {args.target_recall:.2f} on validation.")
        else:
            thr, val_m = picked
            test_m = _metrics_at_threshold(test_prob, y_test, thr)
            recommended = {"threshold": thr, "val": val_m, "test": test_m}
            print(f"[INFO] Recommended threshold = {thr:.3f}")
            _print_metrics_row("VAL", val_m)
            _print_metrics_row("TEST", test_m)
            if test_m["fall_fnr"] > cfg.TARGET_FNR:
                print(f"[WARN] Test FNR {test_m['fall_fnr']:.3f} exceeds target "
                      f"{cfg.TARGET_FNR:.2f}.")

    # --- Threshold sweep on the test split ------------------------------------
    sweep_rows = []
    if args.sweep:
        print("-" * 78)
        print(">>> Threshold sweep on TEST split (* = FNR within target)")
        print(f"  {'thr':>5s} {'recall':>7s} {'FNR':>7s} {'prec':>7s} {'F1':>7s} "
              f"{'TP':>4s} {'FN':>4s} {'FP':>4s} {'TN':>4s}")
        for thr in cfg.SWEEP_THRESHOLDS:
            m = _metrics_at_threshold(test_prob, y_test, float(thr))
            sweep_rows.append(m)
            mark = " *" if m["fall_fnr"] <= cfg.TARGET_FNR else ""
            print(f"  {thr:5.2f} {m['fall_recall']:7.3f} {m['fall_fnr']:7.3f} "
                  f"{m['fall_precision']:7.3f} {m['fall_f1']:7.3f} "
                  f"{m['tp']:4d} {m['fn']:4d} {m['fp']:4d} {m['tn']:4d}{mark}")

    # --- Cross-validated precision (apples-to-apples with the siblings) -------
    # The fixed single split above is one noisy draw; its precision is NOT
    # comparable to cross_validate_svm.py or compare_classical_ml.py, which
    # average over held-out trial folds. Report the same trial-grouped CV number
    # here for THIS config so the headline precision lines up with those scripts.
    crossval = None
    if args.crossval:
        print("-" * 78)
        print(">>> Cross-validated precision for this config (trial-grouped, "
              f"{cfg.CROSSVAL_FOLDS}x{cfg.CROSSVAL_INNER_FOLDS} fold)")
        print("    [HEADLINE: comparable to cross_validate_svm.py & "
              "compare_classical_ml.py]")
        crossval = crossval_fixed_config(
            kernel=args.kernel, C=args.C, gamma=args.gamma,
            class_weight=class_weight, target_recall=args.target_recall,
            data_path=Path(cfg.DATA_PATH),
            n_folds=cfg.CROSSVAL_FOLDS, inner_folds=cfg.CROSSVAL_INNER_FOLDS,
            split_seed=cfg.CROSSVAL_SPLIT_SEED,
        )
        if crossval is None:
            print(f"[WARN] Config never reached recall {args.target_recall:.2f} "
                  f"in inner CV; no cross-validated precision produced.")
        else:
            mp = crossval["mean"]["fall_precision"]
            mr = crossval["mean"]["fall_recall"]
            mf = crossval["mean"]["fall_f1"]
            pooled = crossval["pooled"]
            for row in crossval["folds"]:
                print(f"  [fold {row['fold']}] thr={row['threshold']:.3f}  "
                      f"TP={row['tp']:<3d} FN={row['fn']:<3d} FP={row['fp']:<3d} "
                      f"TN={row['tn']:<3d}  recall={row['fall_recall']:.3f} "
                      f"prec={row['fall_precision']:.3f} f1={row['fall_f1']:.3f}")
            print(f"  MEAN  precision={mp['mean']:.3f} +/- {mp['std']:.3f}   "
                  f"recall={mr['mean']:.3f} +/- {mr['std']:.3f}   "
                  f"f1={mf['mean']:.3f} +/- {mf['std']:.3f}")
            print(f"  POOLED over all test folds: TP={pooled['tp']} FN={pooled['fn']} "
                  f"FP={pooled['fp']} TN={pooled['tn']}  "
                  f"precision={pooled['fall_precision']:.3f} "
                  f"recall={pooled['fall_recall']:.3f}")

    # --- Write the report to experiments_svm/<run>/ ---------------------------
    run_name = args.run_name or f"{cfg.RUN_PREFIX}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir = cfg.EXPERIMENTS_SVM_DIR / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "run_name": run_name,
        "kind": "train_eval",
        "note": "Report only. No artifact exported to live_continuous/.",
        "source_experiment": experiment.as_posix(),
        "model": {
            "type": "svm",
            "kernel": args.kernel,
            "C": args.C,
            "gamma": resolved_gamma if resolved_gamma is not None else args.gamma,
            "class_weight": str(class_weight),
            "random_state": cfg.RANDOM_STATE,
        },
        "platt": {"a": platt_a, "b": platt_b},
        "feature_count": int(FEATURE_COUNT),
        "n_windows": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "fixed_threshold": {"threshold": round(float(args.threshold), 4), **fixed},
        "target_recall": args.target_recall,
        "target_fnr": cfg.TARGET_FNR,
        "recommended_operating_point": recommended,
        "sweep": sweep_rows,
        "crossval_precision": crossval,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("-" * 78)
    print(f"[INFO] Report saved to: {(out_dir / 'metrics.json').resolve()}")

    if cfg.SAVE_PROBABILITIES:
        np.savez_compressed(
            out_dir / "predictions.npz",
            val_prob=val_prob, y_val=y_val,
            test_prob=test_prob, y_test=y_test,
        )
        print(f"[INFO] Probabilities saved to: {(out_dir / 'predictions.npz').resolve()}")

    # --- Headline summary -----------------------------------------------------
    print("-" * 78)
    print(">>> SUMMARY")
    if crossval is not None:
        mp = crossval["mean"]["fall_precision"]
        print(f"    Cross-validated fall precision (HEADLINE, comparable): "
              f"{mp['mean']:.3f} +/- {mp['std']:.3f}  "
              f"(pooled {crossval['pooled']['fall_precision']:.3f})")
    print(f"    Single fixed-split fall precision @ thr {args.threshold:.2f} "
          f"(diagnostic): val={fixed['val']['fall_precision']:.3f} "
          f"test={fixed['test']['fall_precision']:.3f}")

    print("[INFO] This run did NOT export a deployable model. When you are happy")
    print("       with a config, export it with:")
    print(f"         python ml_classical/train_export_svm.py --kernel {args.kernel} "
          f"--C {args.C} --gamma {args.gamma}")
    print("=" * 78)


if __name__ == "__main__":
    main()
