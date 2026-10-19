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

from live_continuous.features import FEATURE_COUNT
from ml_classical import config_svm as cfg
from ml_classical.train_export_svm import (
    _classification_metrics,
    _parse_gamma,
    train_svm,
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

    print("[INFO] This run did NOT export a deployable model. When you are happy")
    print("       with a config, export it with:")
    print(f"         python ml_classical/train_export_svm.py --kernel {args.kernel} "
          f"--C {args.C} --gamma {args.gamma}")
    print("=" * 78)


if __name__ == "__main__":
    main()
