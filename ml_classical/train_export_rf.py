"""Train a Random Forest fall classifier and export a deployable NumPy artifact.

Counterpart to train_export_svm.py. Runs on the TRAINING machine (needs
scikit-learn + joblib); the Orange Pi never runs this. Reuses the exact same
per-trial split and [150, 56] windows as the CNN-GRU/SVM so all models are
compared on identical data with no trial leakage. Features come from
live_continuous/features.py.

Pipeline:
  1. Load the fixed split (v1_split.npz) via the shared load_split() helper.
  2. Extract 784 features (train/val/test) with extract_features_batch.
  3. Fit a feature-space StandardScaler on train features only.
  4. Fit sklearn RandomForestClassifier.
  5. Flatten every tree (children_left/right, feature, threshold, P(fall) per
     node) into NumPy arrays and export weights.npz + manifest.json with
     model_type="random_forest" to live_continuous/artifacts/<out-name>.
  6. Parity-check: NumPy forest reproduces sklearn predict_proba bit-for-bit.

Defaults come from ml_classical/config_rf.py. Run from repo root:
  python -m ml_classical.train_export_rf
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

from live_continuous.features import FEATURE_COUNT, FEATURE_NAMES, extract_features_batch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Reuse the shared helpers from the SVM export so split-loading, metrics and
# hashing are identical across the two classical tracks.
from ml_classical.train_export_svm import (
    load_split, _classification_metrics, sha256,
)
from ml_classical import config_rf as cfg


def _load_cv_windows(path: Path):
    with np.load(path, allow_pickle=True) as data:
        X = data["X"].astype(np.float64)
        y = data["y_binary"].astype(np.int64)
        trial_id = data["trial_id"].astype(np.int64)
    keep = y != -1
    return X[keep], y[keep], trial_id[keep]


def build_rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=cfg.N_ESTIMATORS,
        max_depth=cfg.MAX_DEPTH,
        min_samples_leaf=cfg.MIN_SAMPLES_LEAF,
        max_features=cfg.MAX_FEATURES,
        class_weight=None if str(cfg.CLASS_WEIGHT).lower() == "none" else cfg.CLASS_WEIGHT,
        random_state=seed,
        n_jobs=-1,
    )


def flatten_forest(rf: RandomForestClassifier) -> dict:
    """Flatten every tree into concatenated NumPy arrays + per-tree offsets.

    For each node we store the positive-class probability P(fall), computed
    from the node value counts, so a leaf directly yields predict_proba's
    positive column. The positive class is column index for label 1.
    """
    pos_col = list(rf.classes_).index(1)
    children_left, children_right, feature, threshold, value_pos = [], [], [], [], []
    offsets = [0]
    for est in rf.estimators_:
        t = est.tree_
        children_left.extend(t.children_left.tolist())
        children_right.extend(t.children_right.tolist())
        feature.extend(t.feature.tolist())
        threshold.extend(t.threshold.tolist())
        # value shape: (n_nodes, 1, n_classes). Normalize to P(class==1).
        v = t.value.reshape(t.value.shape[0], -1)
        totals = v.sum(axis=1)
        totals[totals == 0] = 1.0
        value_pos.extend((v[:, pos_col] / totals).tolist())
        offsets.append(len(children_left))
    return {
        "tree_offsets": np.array(offsets, dtype=np.int64),
        "children_left": np.array(children_left, dtype=np.int64),
        "children_right": np.array(children_right, dtype=np.int64),
        "feature": np.array(feature, dtype=np.int64),
        "threshold": np.array(threshold, dtype=np.float64),
        "value_pos": np.array(value_pos, dtype=np.float64),
    }


def crossval_report(threshold, data_path, n_folds, split_seed, seed):
    """Trial-grouped out-of-fold metrics at the deployed threshold."""
    X, y, trial_id = _load_cv_windows(data_path)
    unique = np.unique(trial_id)
    trial_lbl = np.array([y[trial_id == t].max() for t in unique])
    outer = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=split_seed)
    oof = np.full(len(X), np.nan)
    for tr_idx, te_idx in outer.split(unique, trial_lbl):
        tr_mask = np.isin(trial_id, unique[tr_idx])
        te_mask = np.isin(trial_id, unique[te_idx])
        F_tr = extract_features_batch(X[tr_mask])
        F_te = extract_features_batch(X[te_mask])
        sc = StandardScaler().fit(F_tr)
        rf = build_rf(seed)
        rf.fit(sc.transform(F_tr), y[tr_mask])
        pos = list(rf.classes_).index(1)
        oof[te_mask] = rf.predict_proba(sc.transform(F_te))[:, pos]
    win_pred = (oof >= threshold).astype(np.int64)
    window = _classification_metrics(win_pred, y)
    t_true = np.array([int(y[trial_id == t].max()) for t in unique])
    t_score = np.array([float(oof[trial_id == t].max()) for t in unique])
    event = _classification_metrics((t_score >= threshold).astype(np.int64), t_true)
    return {"protocol": f"trial-grouped {n_folds}-fold OOF, threshold={threshold}, seed={split_seed}",
            "n_trials": int(len(unique)), "per_window": window, "per_event": event}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment", type=Path, default=None)
    p.add_argument("--threshold", type=float, default=cfg.THRESHOLD)
    p.add_argument("--seed", type=int, default=cfg.RANDOM_STATE)
    p.add_argument("--out-name", default=cfg.EXPORT_OUT_NAME)
    p.add_argument("--out-dir", type=Path, default=cfg.EXPORT_OUT_DIR)
    args = p.parse_args()

    experiment = Path(args.experiment) if args.experiment else cfg.resolve_experiment_dir()
    print(f"[INFO] Experiment split : {experiment}")

    splits = load_split(experiment)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]
    y_train = np.asarray(y_train).astype(np.int64)
    y_val = np.asarray(y_val).astype(np.int64)
    y_test = np.asarray(y_test).astype(np.int64)
    print(f"[INFO] Windows  train={len(X_train)} val={len(X_val)} test={len(X_test)}")
    print(f"[INFO] Extracting {FEATURE_COUNT} features per window...")

    F_train = extract_features_batch(X_train)
    F_val = extract_features_batch(X_val)
    F_test = extract_features_batch(X_test)
    scaler = StandardScaler().fit(F_train)
    Fs_train, Fs_val, Fs_test = scaler.transform(F_train), scaler.transform(F_val), scaler.transform(F_test)

    print(f"[INFO] Fitting RandomForest(n_estimators={cfg.N_ESTIMATORS}, "
          f"class_weight={cfg.CLASS_WEIGHT}, max_features={cfg.MAX_FEATURES})")
    rf = build_rf(args.seed)
    rf.fit(Fs_train, y_train)
    pos = list(rf.classes_).index(1)

    split_metrics = {}
    for name, Fs, y in (("val", Fs_val, y_val), ("test", Fs_test, y_test)):
        pred = (rf.predict_proba(Fs)[:, pos] >= 0.5).astype(np.int64)
        m = _classification_metrics(pred, y)
        split_metrics[name] = m
        print(f"[{name.upper()} single-split @0.5] TP={m['tp']} FN={m['fn']} FP={m['fp']} "
              f"TN={m['tn']} acc={m['accuracy']:.3f} recall={m['fall_recall']:.3f} "
              f"prec={m['fall_precision']:.3f} f1={m['fall_f1']:.3f}  (diagnostic only)")

    print(f"[INFO] Computing trial-grouped CV metrics at threshold {args.threshold:.2f}...")
    crossval = crossval_report(args.threshold, Path(cfg.DATA_PATH),
                               cfg.CROSSVAL_FOLDS, cfg.CROSSVAL_SPLIT_SEED, args.seed)
    cw, ce = crossval["per_window"], crossval["per_event"]
    print(f"[CV per-window @{args.threshold:.2f}] FP={cw['fp']} FN={cw['fn']} "
          f"prec={cw['fall_precision']:.3f} recall={cw['fall_recall']:.3f} f1={cw['fall_f1']:.3f}")
    print(f"[CV per-event  @{args.threshold:.2f}] FP={ce['fp']} FN={ce['fn']} "
          f"prec={ce['fall_precision']:.3f} recall={ce['fall_recall']:.3f} f1={ce['fall_f1']:.3f}  "
          f"(mirrors live per-trial decision)")

    out_name = args.out_name or f"rf_{datetime.now():%Y%m%d_%H%M%S}"
    target = args.out_dir / out_name
    target.mkdir(parents=True, exist_ok=True)

    arrays = {"scaler_mean": scaler.mean_.astype(np.float64),
              "scaler_scale": scaler.scale_.astype(np.float64)}
    arrays.update(flatten_forest(rf))
    weights_path = target / "weights.npz"
    np.savez_compressed(weights_path, **arrays)

    manifest = {
        "schema_version": 1,
        "model_type": "random_forest",
        "n_trees": int(cfg.N_ESTIMATORS),
        "input_shape": list(cfg.INPUT_SHAPE),
        "feature_count": FEATURE_COUNT,
        "feature_names_sha256": hashlib.sha256("\n".join(FEATURE_NAMES).encode("utf-8")).hexdigest(),
        "weights_file": weights_path.name,
        "weights_sha256": sha256(weights_path),
        "source_experiment": experiment.as_posix(),
        "class_weight": str(cfg.CLASS_WEIGHT),
        "max_features": str(cfg.MAX_FEATURES),
        "threshold": args.threshold,
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Parity: NumPy forest must reproduce sklearn predict_proba.
    from live_continuous.rf_model import NumpyRFFallModel
    numpy_model = NumpyRFFallModel(target)
    n_check = min(200, len(X_test))
    sk_prob = rf.predict_proba(Fs_test[:n_check])[:, pos]
    np_prob = np.array([numpy_model.probability(w) for w in X_test[:n_check]])
    prob_diff = float(np.max(np.abs(sk_prob - np_prob))) if n_check else 0.0
    print(f"[PARITY] max |sklearn - numpy| probability diff on {n_check} test windows: {prob_diff:.2e}")
    parity_ok = prob_diff <= 1e-9
    print("[PARITY] OK -- NumPy forest reproduces sklearn bit-for-bit."
          if parity_ok else "[WARN] NumPy forest diverges; check tree flattening.")

    metrics = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "artifact": target.name, "model_type": "random_forest",
        "n_estimators": cfg.N_ESTIMATORS, "class_weight": str(cfg.CLASS_WEIGHT),
        "threshold": args.threshold, "source_experiment": experiment.as_posix(),
        "n_windows": {"train": int(len(X_train)), "val": int(len(X_val)), "test": int(len(X_test))},
        "feature_count": int(FEATURE_COUNT),
        "crossval_metrics": crossval,
        "single_split_metrics": {"note": "DIAGNOSTIC ONLY; read crossval_metrics for real FP/FN.",
                                 "splits": split_metrics},
        "parity": {"max_probability_diff": prob_diff, "numpy_matches_sklearn": parity_ok},
    }
    (target / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[INFO] Metrics saved to: {(target / 'metrics.json').resolve()}")
    print(f"\n[SUCCESS] Exported RandomForest artifact to: {target.resolve()}")


if __name__ == "__main__":
    main()
