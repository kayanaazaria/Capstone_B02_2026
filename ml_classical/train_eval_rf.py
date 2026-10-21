"""Train a Random Forest on the fixed split, score it, write a report. No export.

Counterpart to train_eval_svm.py for RandomForest. Produces the honest
trial-grouped cross-validated metrics (the HEADLINE, comparable to
compare_classical_ml.py's random_forest and to the SVM eval), a single
fixed-split diagnostic, and a threshold sweep -- all saved to
ml_classical/experiments_rf/<prefix>_<timestamp>/metrics.json. Never writes a
deployable artifact; use train_export_rf.py for that.

Run from repo root:  python -m ml_classical.train_eval_rf
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold

from live_continuous.features import FEATURE_COUNT, extract_features_batch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml_classical.train_export_svm import load_split, _classification_metrics
from ml_classical.train_export_rf import build_rf, _load_cv_windows, crossval_report
from ml_classical import config_rf as cfg


def main() -> None:
    experiment = cfg.resolve_experiment_dir()
    print(f"[INFO] Experiment split : {experiment}")
    splits = load_split(experiment)
    X_train, y_train = splits["train"]; y_train = np.asarray(y_train).astype(np.int64)
    X_val, y_val = splits["val"]; y_val = np.asarray(y_val).astype(np.int64)
    X_test, y_test = splits["test"]; y_test = np.asarray(y_test).astype(np.int64)
    print(f"[INFO] Windows train={len(X_train)} val={len(X_val)} test={len(X_test)}")

    F_train = extract_features_batch(X_train)
    F_val = extract_features_batch(X_val)
    F_test = extract_features_batch(X_test)
    scaler = StandardScaler().fit(F_train)
    Fs_train, Fs_val, Fs_test = scaler.transform(F_train), scaler.transform(F_val), scaler.transform(F_test)

    rf = build_rf(cfg.RANDOM_STATE)
    rf.fit(Fs_train, y_train)
    pos = list(rf.classes_).index(1)

    # --- threshold sweep on validation (single split, diagnostic) ---
    val_prob = rf.predict_proba(Fs_val)[:, pos]
    print("\n>>> Threshold sweep (val single split, diagnostic)")
    print(f"  {'thr':>5} {'prec':>6} {'rec':>6} {'f1':>6} {'FP':>4} {'FN':>4}")
    sweep = []
    for thr in cfg.SWEEP_THRESHOLDS:
        pred = (val_prob >= thr).astype(np.int64)
        m = _classification_metrics(pred, y_val)
        sweep.append({"threshold": thr, **m})
        print(f"  {thr:5.2f} {m['fall_precision']:6.3f} {m['fall_recall']:6.3f} "
              f"{m['fall_f1']:6.3f} {m['fp']:4d} {m['fn']:4d}")

    # --- single fixed-split test metrics @ configured threshold ---
    split_metrics = {}
    for name, Fs, y in (("val", Fs_val, y_val), ("test", Fs_test, y_test)):
        prob = rf.predict_proba(Fs)[:, pos]
        m = _classification_metrics((prob >= cfg.THRESHOLD).astype(np.int64), y)
        split_metrics[name] = m
        print(f"[{name.upper()} @ {cfg.THRESHOLD}] TP={m['tp']} FN={m['fn']} FP={m['fp']} "
              f"TN={m['tn']} recall={m['fall_recall']:.3f} prec={m['fall_precision']:.3f} "
              f"f1={m['fall_f1']:.3f}")

    # --- HEADLINE: trial-grouped CV ---
    print("\n>>> Cross-validated metrics (trial-grouped, HEADLINE)")
    cv = crossval_report(cfg.THRESHOLD, Path(cfg.DATA_PATH),
                         cfg.CROSSVAL_FOLDS, cfg.CROSSVAL_SPLIT_SEED, cfg.RANDOM_STATE)
    cw, ce = cv["per_window"], cv["per_event"]
    print(f"  per-window: recall={cw['fall_recall']:.3f} prec={cw['fall_precision']:.3f} "
          f"f1={cw['fall_f1']:.3f} FP={cw['fp']} FN={cw['fn']}")
    print(f"  per-event : recall={ce['fall_recall']:.3f} prec={ce['fall_precision']:.3f} "
          f"f1={ce['fall_f1']:.3f} FP={ce['fp']} FN={ce['fn']}")

    out_dir = cfg.EXPERIMENTS_RF_DIR / f"{cfg.RUN_PREFIX}_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "experiment": experiment.as_posix(),
        "model_type": "random_forest",
        "n_estimators": cfg.N_ESTIMATORS, "class_weight": str(cfg.CLASS_WEIGHT),
        "threshold": cfg.THRESHOLD, "feature_count": int(FEATURE_COUNT),
        "n_windows": {"train": int(len(X_train)), "val": int(len(X_val)), "test": int(len(X_test))},
        "crossval_metrics": cv,
        "single_split_metrics": split_metrics,
        "threshold_sweep_val": sweep,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if cfg.SAVE_PROBABILITIES:
        np.savez_compressed(out_dir / "predictions.npz",
                            val_prob=rf.predict_proba(Fs_val)[:, pos], y_val=y_val,
                            test_prob=rf.predict_proba(Fs_test)[:, pos], y_test=y_test)
    print(f"\n[INFO] Report saved to: {(out_dir / 'metrics.json').resolve()}")
    print("[INFO] This run did NOT export a deployable model. Export with:")
    print("         python -m ml_classical.train_export_rf")


if __name__ == "__main__":
    main()
