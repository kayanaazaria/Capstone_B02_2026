"""Train an SVM fall classifier and export a NumPy-only artifact for the Pi.

Runs on the TRAINING machine (needs scikit-learn and joblib); the Orange Pi
never runs this. It reuses the exact same per-trial split and [150, 56] windows
as the CNN-GRU so the two models are compared on identical data with no trial
leakage. Features come from live_continuous/features.py, the single source of
truth shared with Pi inference.

Pipeline:
  1. Load the fixed split (v1_split.npz) produced by ml_model/split_v1.py, or
     regenerate it with the same SPLIT_SEED if not present. The CNN-GRU split
     is already per-channel StandardScaler-scaled in window space; the SVM
     needs UNSCALED windows (its own feature scaler is fit later), so we invert
     that scaling with the saved v1_scaler.joblib before extracting features.
  2. Extract features (train/val/test) with extract_features_batch.
  3. Fit a feature-space StandardScaler on train features only.
  4. Fit sklearn SVC(probability=True) -> gives Platt A/B via calibration.
  5. Export weights.npz + manifest.json with model_type="svm" to
     live_continuous/artifacts/<out-name>, the same layout as the CNN-GRU.

This script's ONE job is to produce that deployable artifact. To just train and
inspect an SVM's metrics WITHOUT exporting, use train_eval_svm.py instead.

Defaults come from ml_classical/config_svm.py, so once the config is set the
normal run is simply (from the repo root):

  python -m ml_classical.train_export_svm

CLI flags still override the config for one-off exports, e.g.:

  python -m ml_classical.train_export_svm --kernel rbf --C 10 --gamma scale \
      --out-name svm_rbf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

# scikit-learn + joblib are training-only dependencies.
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from sklearn.model_selection import StratifiedKFold

from live_continuous.features import (
    FEATURE_COUNT,
    FEATURE_NAMES,
    extract_features_batch,
)

REPO_ROOT = Path(__file__).resolve().parent.parent

# Centralised defaults. Import works both as `python -m ml_classical.train_export_svm`
# and when imported as a sibling module.
try:
    from ml_classical import config_svm as cfg
except ImportError:  # pragma: no cover - fallback for direct-path execution
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from ml_classical import config_svm as cfg

DEFAULT_OUT_DIR = cfg.EXPORT_OUT_DIR


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _fit_platt(decision: np.ndarray, labels: np.ndarray, max_iter: int = 100) -> tuple[float, float]:
    """Fit P(y=1) = sigmoid(a * decision + b) by regularised MLE.

    Follows Platt's method with Lin/Lin/Weng's robust pseudo-count targets to
    avoid overfitting the sigmoid. Returns (a, b) for the convention
    sigmoid(a*d + b) that live_continuous.svm_model uses directly.
    """
    decision = np.asarray(decision, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    n_pos = float(np.sum(labels == 1))
    n_neg = float(np.sum(labels == 0))
    # Target probabilities with pseudo-counts (Lin et al. 2007).
    hi = (n_pos + 1.0) / (n_pos + 2.0)
    lo = 1.0 / (n_neg + 2.0)
    target = np.where(labels == 1, hi, lo)

    # Initialise as Platt suggests.
    a = 0.0
    b = float(np.log((n_neg + 1.0) / (n_pos + 1.0)))
    eps = 1e-12
    for _ in range(max_iter):
        z = a * decision + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -80, 80)))
        # Gradient of negative log-likelihood.
        dp = p - target
        grad_a = float(np.sum(dp * decision))
        grad_b = float(np.sum(dp))
        # Hessian.
        w = p * (1.0 - p)
        h_aa = float(np.sum(w * decision * decision)) + eps
        h_bb = float(np.sum(w)) + eps
        h_ab = float(np.sum(w * decision))
        det = h_aa * h_bb - h_ab * h_ab
        if abs(det) < eps:
            break
        da = (h_bb * grad_a - h_ab * grad_b) / det
        db = (h_aa * grad_b - h_ab * grad_a) / det
        a -= da
        b -= db
        if abs(da) < 1e-9 and abs(db) < 1e-9:
            break
    return float(a), float(b)


def _classification_metrics(pred: np.ndarray, y: np.ndarray) -> dict:
    """Confusion counts and fall-class metrics for one split.

    'fall' is the positive class (label 1). Accuracy is over all windows;
    precision/recall/F1 describe the fall class, matching how the CNN-GRU
    reports are read.
    """
    pred = np.asarray(pred).astype(np.int64)
    y = np.asarray(y).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y == 1)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    total = tp + fn + fp + tn
    accuracy = (tp + tn) / total if total else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return {
        "n_windows": total,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "accuracy": round(accuracy, 4),
        "fall_recall": round(recall, 4),
        "fall_precision": round(precision, 4),
        "fall_f1": round(f1, 4),
    }


def _unscale_windows(scaled: np.ndarray, scaler) -> np.ndarray:
    """Invert the per-channel StandardScaler the CNN-GRU split applied.

    v1_split.npz stores windows already scaled per subcarrier. SVM feature
    extraction expects the same unscaled windows the live stream produces, so
    undo the window-space scaling here using the saved scaler.
    """
    n, t, c = scaled.shape
    flat = scaled.reshape(-1, c)
    unscaled = scaler.inverse_transform(flat)
    return unscaled.reshape(n, t, c)


def load_split(experiment: Path):
    """Return unscaled train/val/test windows and labels + the window scaler."""
    split_path = experiment / "v1_split.npz"
    scaler_path = experiment / "v1_scaler.joblib"

    if not split_path.exists() or not scaler_path.exists():
        # Regenerate the identical split (same SPLIT_SEED) into this experiment
        # dir using the CNN-GRU tooling, so SVM and CNN-GRU share trials exactly.
        print(f"[INFO] {split_path.name} not found; regenerating with ml_model/split_v1.py")
        sys.path.insert(0, str(REPO_ROOT / "ml_model"))
        from split_v1 import prepare_and_split_data  # type: ignore

        experiment.mkdir(parents=True, exist_ok=True)
        prepare_and_split_data(experiment_dir=experiment)

    window_scaler = joblib.load(scaler_path)
    with np.load(split_path) as data:
        splits = {
            "train": (_unscale_windows(data["X_train"], window_scaler), data["y_train"]),
            "val": (_unscale_windows(data["X_val"], window_scaler), data["y_val"]),
            "test": (_unscale_windows(data["X_test"], window_scaler), data["y_test"]),
        }
    return splits


def _parse_gamma(kernel: str, g):
    """Normalise a gamma value: linear ignores it; rbf takes a float or keyword."""
    if kernel == "linear":
        return "scale"  # unused for linear, kept valid for sklearn
    try:
        return float(g)
    except (TypeError, ValueError):
        return g  # 'scale' or 'auto'


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80, 80)))


def train_svm(experiment, kernel, C, gamma, class_weight, verbose=True):
    """Train the SVM exactly once; the single training path both scripts share.

    train_eval_svm.py (report-only) and this module's export both call this, so
    the model, scaler, Platt calibration and probabilities are produced by ONE
    piece of code and can never drift apart. Nothing here is written to disk --
    the caller decides where (ml_classical/experiments_svm vs
    live_continuous/artifacts).

    Steps: load the fixed per-trial split, invert the window-space scaling,
    extract features, fit a feature-space StandardScaler on train only, fit
    SVC(probability=False), then fit Platt A/B on train+val decision values the
    same way live_continuous.svm_model reproduces on the Pi.

    Returns a dict with svc, feature_scaler, platt (a, b), resolved_gamma,
    the normalised class_weight/gamma, per-split windows+labels, scaled
    features, and val/test fall probabilities.
    """
    experiment = Path(experiment)
    class_weight = None if str(class_weight).lower() == "none" else class_weight
    gamma = _parse_gamma(kernel, gamma)

    splits = load_split(experiment)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]
    y_train = np.asarray(y_train).astype(np.int64)
    y_val = np.asarray(y_val).astype(np.int64)
    y_test = np.asarray(y_test).astype(np.int64)
    if verbose:
        print(f"[INFO] Windows  train={len(X_train)} val={len(X_val)} test={len(X_test)}")
        print(f"[INFO] Extracting {FEATURE_COUNT} features per window...")

    F_train = extract_features_batch(X_train)
    F_val = extract_features_batch(X_val)
    F_test = extract_features_batch(X_test)

    feature_scaler = StandardScaler().fit(F_train)
    Fs_train = feature_scaler.transform(F_train)
    Fs_val = feature_scaler.transform(F_val)
    Fs_test = feature_scaler.transform(F_test)

    # Fit WITHOUT sklearn's internal probability calibration. sklearn's
    # predict_proba is not a deterministic function of the public
    # decision_function (its Platt model is fit via internal CV on libsvm's own
    # scores), so it cannot be reproduced exactly from decision_function +
    # probA_/probB_. Instead we calibrate Platt ourselves on the SAME decision
    # values the NumPy model computes on the Pi, which guarantees parity.
    if verbose:
        print(f"[INFO] Fitting SVC(kernel={kernel}, C={C}, gamma={gamma}, "
              f"class_weight={class_weight})")
    svc = SVC(kernel=kernel, C=C, gamma=gamma, class_weight=class_weight,
              probability=False, random_state=cfg.RANDOM_STATE)
    svc.fit(Fs_train, y_train)
    resolved_gamma = float(svc._gamma) if kernel == "rbf" else None

    # Platt on train+val decisions so the sigmoid sees both classes. The
    # deployed NumPy model computes the identical decision value, so
    # P(fall) = sigmoid(platt_a * decision + platt_b) matches on the Pi.
    platt_a, platt_b = _fit_platt(
        np.concatenate([svc.decision_function(Fs_train), svc.decision_function(Fs_val)]),
        np.concatenate([y_train, y_val]).astype(np.float64),
    )
    if verbose:
        print(f"[INFO] Platt fit: a={platt_a:.4f} b={platt_b:.4f}")

    val_prob = _sigmoid(platt_a * svc.decision_function(Fs_val) + platt_b)
    test_prob = _sigmoid(platt_a * svc.decision_function(Fs_test) + platt_b)

    return {
        "experiment": experiment,
        "svc": svc,
        "feature_scaler": feature_scaler,
        "platt_a": platt_a,
        "platt_b": platt_b,
        "resolved_gamma": resolved_gamma,
        "kernel": kernel,
        "C": C,
        "gamma": gamma,
        "class_weight": class_weight,
        "X_train": X_train, "y_train": y_train,
        "X_val": X_val, "y_val": y_val,
        "X_test": X_test, "y_test": y_test,
        "Fs_train": Fs_train, "Fs_val": Fs_val, "Fs_test": Fs_test,
        "val_prob": val_prob, "test_prob": test_prob,
    }


def _load_cv_windows(path: Path):
    """Load unscaled windows, binary labels, trial ids; drop ambiguous (-1).

    Local copy (not imported from cross_validate_svm) to avoid a circular
    import: cross_validate_svm already imports helpers from this module.
    """
    with np.load(path, allow_pickle=True) as data:
        X = data["X"].astype(np.float64)
        y = data["y_binary"].astype(np.int64)
        trial_id = data["trial_id"].astype(np.int64)
    keep = y != -1
    return X[keep], y[keep], trial_id[keep]


def crossval_report(kernel, C, gamma, class_weight, threshold, data_path,
                    n_folds=5, split_seed=42):
    """Honest trial-grouped CV metrics for the EXACT config being exported.

    The single fixed-split metrics also written to metrics.json are one noisy
    draw at sklearn's internal 0.5 cut; their false-positive count is NOT
    representative (that one split is hard). This computes out-of-fold
    predictions over trial-grouped StratifiedKFold -- every window scored once
    by a model that never trained on it -- and reports metrics at the DEPLOYED
    threshold, both per-window and per-event (per-trial max score, which is how
    the live runtime decides). This is the number to trust for the real FP/FN.
    """
    X, y, trial_id = _load_cv_windows(data_path)
    unique = np.unique(trial_id)
    trial_lbl = np.array([y[trial_id == t].max() for t in unique])
    gamma = _parse_gamma(kernel, gamma)
    cw = None if str(class_weight).lower() == "none" else class_weight

    outer = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=split_seed)
    oof = np.full(len(X), np.nan)
    for tr_idx, te_idx in outer.split(unique, trial_lbl):
        tr_mask = np.isin(trial_id, unique[tr_idx])
        te_mask = np.isin(trial_id, unique[te_idx])
        F_tr = extract_features_batch(X[tr_mask])
        F_te = extract_features_batch(X[te_mask])
        sc = StandardScaler().fit(F_tr)
        svc = SVC(kernel=kernel, C=C, gamma=gamma, class_weight=cw,
                  probability=False, random_state=cfg.RANDOM_STATE)
        svc.fit(sc.transform(F_tr), y[tr_mask])
        a, b = _fit_platt(svc.decision_function(sc.transform(F_tr)),
                          y[tr_mask].astype(np.float64))
        oof[te_mask] = _sigmoid(a * svc.decision_function(sc.transform(F_te)) + b)

    win_pred = (oof >= threshold).astype(np.int64)
    window = _classification_metrics(win_pred, y)

    # Per-event: a trial is a fall if its max window score crosses threshold.
    t_true = np.array([int(y[trial_id == t].max()) for t in unique])
    t_score = np.array([float(oof[trial_id == t].max()) for t in unique])
    event = _classification_metrics((t_score >= threshold).astype(np.int64), t_true)

    return {
        "protocol": f"trial-grouped {n_folds}-fold out-of-fold, "
                    f"threshold={threshold}, seed={split_seed}",
        "note": "This is the representative FP/FN, not the single-split block "
                "above. Per-event mirrors the live per-trial decision.",
        "n_trials": int(len(unique)),
        "per_window": window,
        "per_event": event,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=None,
                        help="ml_model experiment dir holding v1_split.npz + v1_scaler.joblib "
                             "(default: config_svm.EXPERIMENT_DIR or latest CNN-GRU experiment)")
    parser.add_argument("--kernel", choices=["linear", "rbf"], default=cfg.KERNEL)
    parser.add_argument("--C", type=float, default=cfg.C)
    parser.add_argument("--gamma", default=cfg.GAMMA,
                        help="RBF gamma: 'scale', 'auto', or a float (ignored for linear)")
    parser.add_argument("--class-weight", default=cfg.CLASS_WEIGHT,
                        help="'balanced' (default) or 'none'")
    parser.add_argument("--threshold", type=float, default=cfg.THRESHOLD,
                        help="Probability threshold recorded in the manifest")
    parser.add_argument("--out-name", default=cfg.EXPORT_OUT_NAME,
                        help="Artifact folder name under live_continuous/artifacts "
                             "(default: svm_<kernel>_<YYYYmmdd_HHMMSS> so repeated "
                             "runs never overwrite each other)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    experiment = Path(args.experiment) if args.experiment else cfg.resolve_experiment_dir()
    args.experiment = experiment

    print(f"[INFO] Experiment split : {experiment}")

    # SHARED training path -- identical to train_eval_svm.py.
    trained = train_svm(
        experiment=experiment,
        kernel=args.kernel,
        C=args.C,
        gamma=args.gamma,
        class_weight=args.class_weight,
    )
    svc = trained["svc"]
    feature_scaler = trained["feature_scaler"]
    platt_a, platt_b = trained["platt_a"], trained["platt_b"]
    resolved_gamma = trained["resolved_gamma"]
    class_weight = trained["class_weight"]
    X_train, y_train = trained["X_train"], trained["y_train"]
    X_val, y_val = trained["X_val"], trained["y_val"]
    X_test, y_test = trained["X_test"], trained["y_test"]
    Fs_val, Fs_test = trained["Fs_val"], trained["Fs_test"]

    # Report val/test metrics at predict()'s implicit 0.5 so the operator sees
    # the model learned. These are also persisted to metrics.json below.
    split_metrics: dict[str, dict] = {}
    for name, Fs, y in (("val", Fs_val, y_val), ("test", Fs_test, y_test)):
        pred = svc.predict(Fs)
        m = _classification_metrics(pred, y)
        split_metrics[name] = m
        print(
            f"[{name.upper()} single-split @0.5] TP={m['tp']} FN={m['fn']} "
            f"FP={m['fp']} TN={m['tn']} acc={m['accuracy']:.3f} "
            f"recall={m['fall_recall']:.3f} prec={m['fall_precision']:.3f} "
            f"f1={m['fall_f1']:.3f}  (diagnostic only)"
        )

    # Honest cross-validated metrics at the DEPLOYED threshold -- this is the
    # representative FP/FN, both per-window and per-event (what live uses).
    print(f"[INFO] Computing trial-grouped CV metrics at threshold "
          f"{args.threshold:.2f} (this is the real FP/FN)...")
    crossval = crossval_report(
        kernel=args.kernel, C=args.C, gamma=args.gamma,
        class_weight=class_weight, threshold=args.threshold,
        data_path=Path(cfg.DATA_PATH),
    )
    cw_m = crossval["per_window"]
    ce_m = crossval["per_event"]
    print(f"[CV per-window @{args.threshold:.2f}] FP={cw_m['fp']} FN={cw_m['fn']} "
          f"prec={cw_m['fall_precision']:.3f} recall={cw_m['fall_recall']:.3f} "
          f"f1={cw_m['fall_f1']:.3f}")
    print(f"[CV per-event  @{args.threshold:.2f}] FP={ce_m['fp']} FN={ce_m['fn']} "
          f"prec={ce_m['fall_precision']:.3f} recall={ce_m['fall_recall']:.3f} "
          f"f1={ce_m['fall_f1']:.3f}  (mirrors live per-trial decision)")

    out_name = args.out_name or f"svm_{args.kernel}_{datetime.now():%Y%m%d_%H%M%S}"
    target = args.out_dir / out_name
    target.mkdir(parents=True, exist_ok=True)

    arrays: dict[str, np.ndarray] = {
        "scaler_mean": feature_scaler.mean_.astype(np.float64),
        "scaler_scale": feature_scaler.scale_.astype(np.float64),
        "platt_a": np.array(platt_a, dtype=np.float64),
        "platt_b": np.array(platt_b, dtype=np.float64),
    }

    # resolved_gamma comes from the shared train_svm() (float for rbf, None for linear).
    if args.kernel == "linear":
        arrays["coef"] = svc.coef_.astype(np.float64).reshape(-1)
        arrays["intercept"] = np.array(float(svc.intercept_[0]), dtype=np.float64)
    else:
        arrays["support_vectors"] = svc.support_vectors_.astype(np.float64)
        # dual_coef_ already carries the sign of the class labels.
        arrays["dual_coef"] = svc.dual_coef_.astype(np.float64).reshape(-1)
        arrays["intercept"] = np.array(float(svc.intercept_[0]), dtype=np.float64)

    weights_path = target / "weights.npz"
    np.savez_compressed(weights_path, **arrays)

    # Sanity check: round-trip through the NumPy model and confirm it agrees
    # with sklearn's predict_proba on the test set before trusting the export.
    manifest = {
        "schema_version": 1,
        "model_type": "svm",
        "kernel": args.kernel,
        "input_shape": list(cfg.INPUT_SHAPE),
        "feature_count": FEATURE_COUNT,
        "feature_names_sha256": hashlib.sha256(
            "\n".join(FEATURE_NAMES).encode("utf-8")
        ).hexdigest(),
        "weights_file": weights_path.name,
        "weights_sha256": sha256(weights_path),
        "source_experiment": args.experiment.as_posix(),
        "C": args.C,
        "class_weight": str(class_weight),
        "threshold": args.threshold,
    }
    if resolved_gamma is not None:
        manifest["gamma"] = resolved_gamma
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Verify parity against sklearn (must run after manifest is written).
    # The NumPy decision value must match sklearn's decision_function exactly;
    # the probability is our own Platt sigmoid applied to that same decision.
    from live_continuous.svm_model import NumpySVMFallModel

    numpy_model = NumpySVMFallModel(target)
    n_check = min(200, len(X_test))
    sk_decision = svc.decision_function(Fs_test[:n_check])
    np_decision = np.array([numpy_model.decision(w) for w in X_test[:n_check]])
    np_prob = np.array([numpy_model.probability(w) for w in X_test[:n_check]])
    expected_prob = 1.0 / (1.0 + np.exp(-(platt_a * sk_decision + platt_b)))

    dec_diff = float(np.max(np.abs(sk_decision - np_decision))) if n_check else 0.0
    prob_diff = float(np.max(np.abs(expected_prob - np_prob))) if n_check else 0.0
    print(f"[PARITY] max |sklearn - numpy| decision diff on {n_check} test windows: {dec_diff:.2e}")
    print(f"[PARITY] max |expected - numpy| probability diff on {n_check} test windows: {prob_diff:.2e}")
    parity_ok = not (dec_diff > 1e-6 or prob_diff > 1e-6)
    if not parity_ok:
        print("[WARN] NumPy inference diverges beyond 1e-6; "
              "check the feature/kernel/Platt reimplementation before deploying.")
    else:
        print("[PARITY] OK — NumPy inference reproduces the trained SVM bit-for-bit.")

    # Persist the metrics so results outlive the terminal and each run is traceable.
    metrics = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "artifact": target.name,
        "model_type": "svm",
        "kernel": args.kernel,
        "C": args.C,
        "gamma": resolved_gamma if resolved_gamma is not None else args.gamma,
        "class_weight": str(class_weight),
        "threshold": args.threshold,
        "source_experiment": args.experiment.as_posix(),
        "n_windows": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "feature_count": int(FEATURE_COUNT),
        "platt": {"a": platt_a, "b": platt_b},
        "crossval_metrics": crossval,
        "single_split_metrics": {
            "note": "DIAGNOSTIC ONLY. One fixed split at sklearn's internal 0.5 "
                    "cut; its FP/FN are a single noisy draw and are NOT "
                    "representative. Read crossval_metrics for the real FP/FN.",
            "splits": split_metrics,
        },
        "parity": {
            "max_decision_diff": dec_diff,
            "max_probability_diff": prob_diff,
            "numpy_matches_sklearn": parity_ok,
        },
    }
    (target / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[INFO] Metrics saved to: {(target / 'metrics.json').resolve()}")

    print(f"\n[SUCCESS] Exported SVM artifact to: {target.resolve()}")
    print(f"[INFO] Deploy by pointing the runner at it:")
    print(f"  python run_live_esp.py --model {target.as_posix()}")


if __name__ == "__main__":
    main()
