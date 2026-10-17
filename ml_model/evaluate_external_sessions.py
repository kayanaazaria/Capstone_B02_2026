"""Evaluate a frozen lab model on separately recorded, manually labeled trials.

Run from the repository root with ``python -m ml_model.evaluate_external_sessions``.
The deployment artifact contains both the lab-trained weights and its saved
training-only StandardScaler. Nothing is fitted on the external sessions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from live_continuous.model import NumpyFallModel


DEFAULT_MODEL = Path("live_continuous/artifacts/cutoff10/seed_2026")
REQUIRED_ARRAYS = {
    "X", "y", "y_binary", "trial_id", "source_csv",
    "window_start_sec", "window_end_sec", "min_fall_overlap_sec",
}
PREDICTION_FIELDS = (
    "room", "person", "source_csv", "trial_id", "activity",
    "window_start_sec", "window_end_sec", "y_binary", "probability",
    "predicted_fall", "included_in_window_metrics",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metrics(targets: np.ndarray, predicted: np.ndarray) -> dict:
    tn = int(np.sum((targets == 0) & ~predicted))
    fp = int(np.sum((targets == 0) & predicted))
    fn = int(np.sum((targets == 1) & ~predicted))
    tp = int(np.sum((targets == 1) & predicted))
    total = tn + fp + fn + tp
    return {
        "windows": total,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp,
        "accuracy": (tn + tp) / total if total else None,
        "fall_precision": tp / (tp + fp) if tp + fp else None,
        "fall_recall": tp / (tp + fn) if tp + fn else None,
        "fall_f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "nonfall_false_positive_rate": fp / (fp + tn) if fp + tn else None,
    }


def load_session(path: Path, model: NumpyFallModel) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        missing = REQUIRED_ARRAYS - set(data.files)
        if missing:
            raise ValueError(f"{path}: missing arrays {sorted(missing)}")
        arrays = {key: data[key] for key in REQUIRED_ARRAYS}

    x = arrays["X"]
    n = len(x)
    if x.ndim != 3 or tuple(x.shape[1:]) != model.input_shape:
        raise ValueError(f"{path}: expected (N, {model.input_shape}), got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{path}: nonfinite CSI values")
    if any(len(arrays[key]) != n for key in REQUIRED_ARRAYS - {"X", "min_fall_overlap_sec"}):
        raise ValueError(f"{path}: array lengths do not match X")
    if not set(np.unique(arrays["y_binary"])).issubset({-1, 0, 1}):
        raise ValueError(f"{path}: unexpected y_binary values")
    if not np.isclose(float(arrays["min_fall_overlap_sec"]), 0.5):
        raise ValueError(f"{path}: expected the 0.5-second fall overlap rule")
    if np.any(arrays["window_end_sec"] <= arrays["window_start_sec"]):
        raise ValueError(f"{path}: invalid window times")
    for trial_id in np.unique(arrays["trial_id"]):
        index = arrays["trial_id"] == trial_id
        if len(np.unique(arrays["source_csv"][index])) != 1:
            raise ValueError(f"{path}: trial_id {trial_id} maps to multiple sources")

    manifest_path = path.parent.parent / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{path}: missing preprocessing manifest {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prep = model.manifest["preprocessing"]
    expected = {
        "butter_cutoff_hz": prep["butterworth_cutoff_hz"],
        "butter_order": prep["butterworth_order"],
        "dc_ema_tau_sec": prep["dc_ema_tau_sec"],
        "window_sec": prep["window_sec"],
        "stride_sec": prep["stride_sec"],
    }
    for key, value in expected.items():
        if not np.isclose(float(manifest[key]), float(value)):
            raise ValueError(f"{path}: {key}={manifest[key]} differs from model {value}")
    if tuple(manifest["filtered_window_shape"]) != model.input_shape:
        raise ValueError(f"{path}: filtered window shape differs from model")
    return arrays


def evaluate_session(room: str, person: str, path: Path,
                     model: NumpyFallModel, threshold: float,
                     output_dir: Path) -> tuple[dict, np.ndarray, np.ndarray]:
    data = load_session(path, model)
    labels = data["y_binary"].astype(np.int64)
    probabilities = np.array([model.probability(window) for window in data["X"]])
    predicted = probabilities >= threshold
    included = labels != -1
    score = metrics(labels[included], predicted[included])

    session_dir = output_dir / f"{room}_{person}"
    session_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = session_dir / "window_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for i in range(len(labels)):
            writer.writerow({
                "room": room, "person": person,
                "source_csv": str(data["source_csv"][i]),
                "trial_id": int(data["trial_id"][i]),
                "activity": str(data["y"][i]),
                "window_start_sec": float(data["window_start_sec"][i]),
                "window_end_sec": float(data["window_end_sec"][i]),
                "y_binary": int(labels[i]),
                "probability": float(probabilities[i]),
                "predicted_fall": bool(predicted[i]),
                "included_in_window_metrics": bool(included[i]),
            })

    trials = []
    for trial_id in np.unique(data["trial_id"]):
        index = data["trial_id"] == trial_id
        source = str(data["source_csv"][np.flatnonzero(index)[0]])
        is_fall_trial = source.split("/", 1)[0].startswith("fall_")
        positive_windows = int(np.sum(index & (labels == 1)))
        detected = bool(np.any(index & (labels == 1) & predicted))
        false_positive_windows = int(np.sum(index & (labels == 0) & predicted))
        trials.append({
            "trial_id": int(trial_id), "source_csv": source,
            "is_fall_trial": is_fall_trial,
            "positive_label_windows": positive_windows,
            "fall_detected_on_positive_window": detected if is_fall_trial else None,
            "false_positive_negative_windows": false_positive_windows,
            "any_false_alarm_on_nonfall_trial": bool(false_positive_windows)
            if not is_fall_trial else None,
        })
    fall_trials = [trial for trial in trials if trial["is_fall_trial"]]
    nonfall_trials = [trial for trial in trials if not trial["is_fall_trial"]]
    no_positive = [trial["source_csv"] for trial in fall_trials
                   if trial["positive_label_windows"] == 0]
    if no_positive:
        raise ValueError(f"{path}: fall trials without positive windows: {no_positive}")
    trial_summary = {
        "fall_trials": len(fall_trials),
        "fall_trials_detected": sum(trial["fall_detected_on_positive_window"] for trial in fall_trials),
        "fall_trial_recall": (sum(trial["fall_detected_on_positive_window"] for trial in fall_trials)
                              / len(fall_trials)) if fall_trials else None,
        "nonfall_trials": len(nonfall_trials),
        "nonfall_trials_with_false_alarm": sum(trial["any_false_alarm_on_nonfall_trial"]
                                               for trial in nonfall_trials),
    }
    result = {
        "room": room, "person": person,
        "source": str(path.resolve()), "source_sha256": sha256(path),
        "preprocessing_manifest": str((path.parent.parent / "manifest.json").resolve()),
        "predictions_csv": str(predictions_path.resolve()),
        "total_windows": len(labels), "ambiguous_excluded": int(np.sum(~included)),
        "window_metrics": score,
        "trial_metrics": trial_summary,
        "trials": trials,
    }
    print(f"{room}/{person}: {score['windows']} scored windows, "
          f"TP={score['true_positive']} FN={score['false_negative']} "
          f"FP={score['false_positive']} TN={score['true_negative']}; "
          f"fall trials detected={trial_summary['fall_trials_detected']}/{trial_summary['fall_trials']}, "
          f"nonfall trials with false alarm="
          f"{trial_summary['nonfall_trials_with_false_alarm']}/{trial_summary['nonfall_trials']}")
    return result, labels[included], predicted[included]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", nargs=3, metavar=("ROOM", "PERSON", "NPZ"),
                        action="append", required=True,
                        help="Repeat for each external room/person labeled dataset")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Defaults to the model manifest's saved threshold")
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory for report.json and per-session predictions")
    args = parser.parse_args()
    model = NumpyFallModel(args.model)
    threshold = float(model.manifest["threshold"] if args.threshold is None else args.threshold)
    if not 0 < threshold < 1:
        parser.error("--threshold must be between 0 and 1")
    seen = set()
    for room, person, _ in args.session:
        if not room.isidentifier() or not person.isidentifier():
            parser.error("ROOM and PERSON must contain letters, digits, or underscores")
        if (room, person) in seen:
            parser.error(f"Duplicate session {room}/{person}")
        seen.add((room, person))
    args.output.mkdir(parents=True, exist_ok=True)
    sessions = []
    all_labels, all_predictions = [], []
    for room, person, path in args.session:
        result, labels, predicted = evaluate_session(
            room, person, Path(path), model, threshold, args.output)
        sessions.append(result)
        all_labels.append(labels)
        all_predictions.append(predicted)
    report = {
        "evaluation_type": "external_room_person_frozen_lab_model",
        "evaluation_unit": "window; trial summaries are separate",
        "fit_on_external_data": False,
        "model": str(args.model.resolve()),
        "model_weights_sha256": model.manifest["weights_sha256"],
        "lab_scaler_sha256": model.manifest["scaler_sha256"],
        "training_source": model.manifest["source_dataset"],
        "threshold": threshold,
        "ambiguous_label_policy": "y_binary=-1 excluded from metrics; predictions retained in CSV",
        "sessions": sessions,
        "pooled_window_metrics": metrics(np.concatenate(all_labels), np.concatenate(all_predictions)),
        "limitations": [
            "Overlapping trial windows are correlated; counts are not independent falls.",
            "Isolated trials do not measure continuous false alarms per hour.",
            "A fall trial is detected only if a positive-labeled window crosses threshold.",
        ],
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved: {report_path.resolve()}")


if __name__ == "__main__":
    main()
