"""Compare any set of deployed artifacts (CNN-GRU and/or SVM) on identical data.

Window-level comparison on the SAME per-trial test split the models were held
out from, so the numbers are directly comparable and free of trial leakage. For
each artifact it reports recall (primary metric for falls), FNR (the project's
<= 30% target), precision, F1 and the window confusion matrix at a threshold.

This is a MODEL-SELECTION aid run on the training machine, not an event-level
score. For event recall / false-alarms-per-hour on a continuous recording, use
run_replay_file.py per model then score_events.py (see README). Window metrics
can still rank candidates before that heavier step.

Example (from repo root):
  python -m ml_classical.benchmark_models \
      --experiment ml_model/experiments/multi_seed_multi_opi_15win_025_150_cutoff10_overlap05_exp_20261009_130213 \
      --models live_continuous/artifacts/cutoff10/seed_2026 \
               live_continuous/artifacts/svm_rbf_dataset
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np

from live_continuous.loader import load_model, read_model_type


def unscale_windows(scaled: np.ndarray, scaler) -> np.ndarray:
    n, t, c = scaled.shape
    return scaler.inverse_transform(scaled.reshape(-1, c)).reshape(n, t, c)


def metrics_at_threshold(probs: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    pred = (probs >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    fnr = fn / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
        "recall": recall, "fnr": fnr, "precision": precision,
        "f1": f1, "specificity": specificity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True,
                        help="experiment dir with v1_split.npz + v1_scaler.joblib")
    parser.add_argument("--models", type=Path, nargs="+", required=True,
                        help="artifact folders to compare")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--split", choices=["test", "val"], default="test")
    parser.add_argument("--sweep", action="store_true",
                        help="Also sweep thresholds per model and report the lowest "
                             "threshold reaching FNR <= --target-fnr with best precision")
    parser.add_argument("--target-fnr", type=float, default=0.30,
                        help="Max acceptable FNR for the sweep recommendation (default 0.30)")
    args = parser.parse_args()

    split_path = args.experiment / "v1_split.npz"
    scaler_path = args.experiment / "v1_scaler.joblib"
    if not split_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(
            f"Need {split_path} and {scaler_path}. Run split_v1.py or "
            "train_export_svm.py first to generate them."
        )

    window_scaler = joblib.load(scaler_path)
    with np.load(split_path) as data:
        X = unscale_windows(data[f"X_{args.split}"], window_scaler)
        y = data[f"y_{args.split}"].astype(int)

    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    print("=" * 78)
    print(f">>> MODEL BENCHMARK on {args.split} split "
          f"({len(y)} windows: {n_pos} fall, {n_neg} non-fall) @ threshold {args.threshold}")
    print("=" * 78)

    header = f"{'model':28s} {'type':8s} {'recall':>7s} {'FNR':>7s} {'prec':>7s} {'F1':>7s} {'TP':>4s} {'FN':>4s} {'FP':>4s} {'TN':>4s}"
    print(header)
    print("-" * len(header))

    rows = []
    prob_cache = {}
    for model_dir in args.models:
        model_type = read_model_type(model_dir)
        model = load_model(model_dir)
        probs = np.array([model.probability(w) for w in X])
        prob_cache[model_dir.name] = probs
        m = metrics_at_threshold(probs, y, args.threshold)
        rows.append((model_dir.name, model_type, m))
        fnr_flag = "" if m["fnr"] <= args.target_fnr else f"  <-- FNR>{args.target_fnr:.0%}!"
        print(f"{model_dir.name:28s} {model_type:8s} "
              f"{m['recall']:7.3f} {m['fnr']:7.3f} {m['precision']:7.3f} {m['f1']:7.3f} "
              f"{m['tp']:4d} {m['fn']:4d} {m['fp']:4d} {m['tn']:4d}{fnr_flag}")

    print("-" * len(header))

    if args.sweep:
        thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
        for model_dir in args.models:
            probs = prob_cache[model_dir.name]
            print(f"\n[SWEEP] {model_dir.name} ({read_model_type(model_dir)})")
            print(f"  {'thr':>5s} {'recall':>7s} {'FNR':>7s} {'prec':>7s} {'F1':>7s}")
            feasible = []
            for thr in thresholds:
                mm = metrics_at_threshold(probs, y, float(thr))
                mark = " *" if mm["fnr"] <= args.target_fnr else ""
                print(f"  {thr:5.2f} {mm['recall']:7.3f} {mm['fnr']:7.3f} "
                      f"{mm['precision']:7.3f} {mm['f1']:7.3f}{mark}")
                if mm["fnr"] <= args.target_fnr:
                    feasible.append((float(thr), mm))
            if feasible:
                # Fall detection prioritises recall. Among thresholds meeting
                # the FNR target, pick the best F1 (balances missed falls vs
                # false alarms); break ties toward higher precision then higher
                # threshold (fewer false alarms).
                best_thr, best_m = max(
                    feasible,
                    key=lambda t: (t[1]["f1"], t[1]["precision"], t[0]),
                )
                print(f"  -> recommended thr={best_thr:.2f} "
                      f"(recall={best_m['recall']:.3f} FNR={best_m['fnr']:.3f} "
                      f"precision={best_m['precision']:.3f} F1={best_m['f1']:.3f})")
            else:
                print(f"  -> no threshold reaches FNR <= {args.target_fnr:.0%} on this split")
    # Rank by recall (primary), then F1 as a tie-break.
    best = max(rows, key=lambda r: (r[2]["recall"], r[2]["f1"]))
    print(f"[*] Highest recall: {best[0]} ({best[1]}) "
          f"recall={best[2]['recall']:.3f} FNR={best[2]['fnr']:.3f} F1={best[2]['f1']:.3f}")
    print("[*] Primary metric is recall / FNR (target FNR <= 30%). Confirm the")
    print("    winner on a continuous session with run_replay_file.py + score_events.py")
    print("    before deploying; window metrics alone are not an event-level verdict.")
    print("=" * 78)


if __name__ == "__main__":
    main()
