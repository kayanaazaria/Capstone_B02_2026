#!/usr/bin/env python3
"""Quick classical-ML baseline comparison against the CNN-GRU.

Standalone, read-only companion to run_comparison.py. It consumes the exact
same manual-label dataset (filtered_windows.npz with X, y_binary, trial_id)
and reproduces run_comparison.py's trial-grouped fold construction
(StratifiedKFold over trials, 5 folds, inner-val split, split_seed=42) so the
numbers are comparable to the deep model. The only difference is the model:
each 1.5s window [150, 56] is reduced to per-window hand-crafted statistical
features, then Random Forest / SVM(RBF) / Gradient Boosting / Logistic
Regression are trained. Fall (positive) metrics mirror the CNN-GRU report.

This does NOT modify any existing file. Run from the repository root:

    python ml_classical/compare_classical_ml.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = (
    ROOT
    / "preprocessing/processed/opi_15win_cutoff10"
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


def extract_features(X: np.ndarray) -> np.ndarray:
    """Per-window hand-crafted features from [N, 150, 56] -> [N, F].

    Goal: describe the physical signature of a fall sharply enough that the
    model separates fall from non-fall better, so BOTH false negatives and
    false positives fall together (a smarter model, not a more trigger-happy
    one). No threshold or class-weight changes are made here.

    Feature groups
    --------------
    1. Per-channel statistics (as before): mean, std, min, max, range,
       mean-abs-diff (motion), energy, max deviation from channel mean.
    2. Per-channel dynamics NEW:
         - jerk: mean & max absolute second difference (sudden onset of a fall)
         - velocity peak: max absolute first difference (fastest change)
         - crest factor: peak / rms (impulsive transient vs steady motion)
    3. Per-channel frequency NEW: fraction of spectral energy in low
       (0-2.5 Hz) / mid (2.5-5 Hz) / high (5+ Hz) bands and the dominant-bin
       index. A fall is a fast, broadband transient; walking/bending is slower
       and narrower, so the band split helps tell them apart.
    4. Cross-channel energy dynamics (as before) PLUS the time location and
       sharpness of the whole-body energy peak (a fall is one sharp spike,
       not a sustained plateau).
    """
    N, T, C = X.shape

    # ── Group 1: per-channel statistics (unchanged) ──────────
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    xmin = X.min(axis=1)
    xmax = X.max(axis=1)
    rng = xmax - xmin
    d1 = np.diff(X, axis=1)                       # velocity [N, T-1, C]
    motion = np.abs(d1).mean(axis=1)
    energy = (X**2).mean(axis=1)
    transient = np.abs(X - mean[:, None, :]).max(axis=1)

    # ── Group 2: per-channel dynamics (new) ──────────────────
    d2 = np.diff(X, n=2, axis=1)                  # jerk [N, T-2, C]
    jerk_mean = np.abs(d2).mean(axis=1)
    jerk_max = np.abs(d2).max(axis=1)
    vel_peak = np.abs(d1).max(axis=1)
    rms = np.sqrt((X**2).mean(axis=1)) + 1e-9
    crest = np.abs(X).max(axis=1) / rms           # impulsiveness

    # ── Group 3: per-channel frequency bands (new) ───────────
    # fs ~= TARGET_SAMPLES / WINDOW_SEC = 150 / 1.5 = 100 Hz nominal; the
    # exact value only scales the band edges below, which we keep in Hz.
    fs = 100.0
    freqs = np.fft.rfftfreq(T, d=1.0 / fs)        # [F]
    spec = np.abs(np.fft.rfft(X, axis=1))         # [N, F, C]
    power = spec**2
    total_power = power.sum(axis=1) + 1e-9        # [N, C]
    low = power[:, freqs < 2.5, :].sum(axis=1) / total_power
    mid = power[:, (freqs >= 2.5) & (freqs < 5.0), :].sum(axis=1) / total_power
    high = power[:, freqs >= 5.0, :].sum(axis=1) / total_power
    dom_bin = freqs[np.argmax(power, axis=1)]     # [N, C] dominant freq (Hz)

    per_channel = np.concatenate(
        [
            mean, std, xmin, xmax, rng, motion, energy, transient,
            jerk_mean, jerk_max, vel_peak, crest,
            low, mid, high, dom_bin,
        ],
        axis=1,
    )

    # ── Group 4: cross-channel energy dynamics ───────────────
    frame_energy = (X**2).sum(axis=2)             # [N, T]
    frame_motion = np.abs(np.diff(frame_energy, axis=1))  # [N, T-1]
    fe_mean = frame_energy.mean(axis=1)
    fe_std = frame_energy.std(axis=1)
    fe_max = frame_energy.max(axis=1)
    # Where in the window the whole-body energy peaks (0..1); a fall tends to
    # spike partway through rather than sit flat.
    peak_pos = frame_energy.argmax(axis=1) / max(T - 1, 1)
    # Sharpness of that peak: max relative to the window's own mean.
    peak_sharp = fe_max / (fe_mean + 1e-9)
    cross = np.stack(
        [
            fe_mean,
            fe_std,
            fe_max,
            frame_motion.mean(axis=1),
            frame_motion.max(axis=1),
            peak_pos,
            peak_sharp,
        ],
        axis=1,
    )
    return np.concatenate([per_channel, cross], axis=1)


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
            kernel="rbf", C=10.0, gamma="scale", class_weight="balanced",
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
    feats_all = extract_features(data["X"])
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
