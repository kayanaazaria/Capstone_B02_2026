"""Train and evaluate fixed-split 12-feature CSI ablations."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path
from statistics import mean, pstdev

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
ML_DIR = ROOT / "ml_model"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from cross_validate import loader, set_seed
from model import CNN1D_GRU_FallDetector
from preprocessing.feature_selection.p2_methods.ica import ICASelector
from preprocessing.feature_selection.p2_methods.manual_variance import ManualVarianceSelector
from preprocessing.feature_selection.p2_methods.pca import PCASelector

from live_continuous.packets import read_csv, unwrap_timestamps
from live_continuous.stream import StreamPreprocessor


BASELINE_COMMIT = "f01a3b2"
BASELINE_CONFIG = "ml_model/experiments/all_rooms_revised/seed_42/config.json"
BASELINE_SPLIT = "ml_model/experiments/all_rooms_revised/split_assignments.csv"
EXISTING_LOCKED_SPLIT = ML_DIR / "cutoff_sweep_experiments/cutoff10/split_assignments.csv"
FEATURE_DIM = 12
SEEDS = (42, 12345, 2026)
SCORING_THRESHOLDS = (0.48, 0.5)
SESSION_INPUTS = (
    (
        "lab_n208/2026-10-17_person_m_continuous_02",
        "data_sessions/lab_n208/2026-10-17_person_m_continuous_02/"
        "csi_live_20261017_141631.csv",
    ),
    (
        "lab_n208/2026-10-24_person_m_continuous_01",
        "data_sessions/lab_n208/2026-10-24_person_m_continuous_01/"
        "csi_live_norm_20261024_152751.csv",
    ),
    (
        "lab_n208/2026-10-24_person_m_continuous_02",
        "data_sessions/lab_n208/2026-10-24_person_m_continuous_02/"
        "csi_live_20261024_153058.csv",
    ),
    (
        "office_room/2026-10-26_person_fk_continuous_03",
        "data_sessions/office_room/2026-10-26_person_fk_continuous_03/"
        "csi_live_20261026_173438.csv",
    ),
    (
        "office_room/2026-10-26_person_fn_continuous_04",
        "data_sessions/office_room/2026-10-26_person_fn_continuous_04/"
        "csi_live_20261026_174503.csv",
    ),
    (
        "office_room/2026-10-26_person_m_continuous_01",
        "data_sessions/office_room/2026-10-26_person_m_continuous_01/"
        "csi_live_20261026_170612.csv",
    ),
    (
        "office_room/2026-10-9_person_m_continuous",
        "data_sessions/office_room/2026-10-9_person_m_continuous/"
        "realtime_record_20261009_155342_ruangan.csv",
    ),
)
TRAINING_SOURCES = (
    (
        "lab_n207",
        "person_m",
        "preprocessing/processed/lab_n207_15win_cutoff10_revised/"
        "manual_labels/filtered_windows.npz",
    ),
    (
        "corridor",
        "person_m",
        "preprocessing/processed/corridor_m_15win_cutoff10/"
        "manual_labels/filtered_windows.npz",
    ),
    (
        "office_room",
        "person_f",
        "preprocessing/processed/office_f_15win_cutoff10/"
        "manual_labels/filtered_windows.npz",
    ),
    (
        "office_room",
        "person_m",
        "preprocessing/processed/office_m_15win_cutoff10/"
        "manual_labels/filtered_windows.npz",
    ),
)
METHODS = {
    "manual_variance": ManualVarianceSelector,
    "pca": PCASelector,
    "ica": ICASelector,
}
PREDICTION_FIELDS = (
    "start_us",
    "end_us",
    "start_sec",
    "end_sec",
    "quality",
    "real_rate_hz",
    "max_gap_sec",
    "probability",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_file(revision: str, relative_path: str) -> bytes:
    return subprocess.check_output(
        ["git", "show", f"{revision}:{relative_path}"],
        cwd=ROOT,
        stderr=subprocess.PIPE,
    )


def read_split_rows(content: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))


def split_map(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str], str]:
    result = {}
    for row in rows:
        key = (row["room"], row["person"], row["source_csv"], row["trial_id"])
        if key in result:
            raise ValueError(f"Duplicate trial in the locked split: {key}")
        if row["split"] not in {"train", "validation"}:
            raise ValueError(f"Unexpected split value for {key}: {row['split']}")
        result[key] = row["split"]
    return result


def load_baseline() -> tuple[bytes, dict]:
    baseline = json.loads(git_file(BASELINE_COMMIT, BASELINE_CONFIG))
    split_bytes = git_file(BASELINE_COMMIT, BASELINE_SPLIT)
    current_split = EXISTING_LOCKED_SPLIT.read_bytes()
    expected_map = split_map(read_split_rows(split_bytes))
    current_map = split_map(read_split_rows(current_split))
    if expected_map != current_map:
        raise ValueError(
            "The saved cutoff-sweep trial assignment no longer matches "
            f"{BASELINE_COMMIT}:{BASELINE_SPLIT}"
        )
    if len(expected_map) != 273:
        raise ValueError(f"Unexpected locked split size: {len(expected_map)} trials")
    if baseline["split"]["split_seed"] != 42:
        raise ValueError("The baseline config does not use split seed 42")
    if baseline["split"]["validation_fraction_per_session"] != 0.2:
        raise ValueError("The baseline config does not use 20% validation")

    seed_configs = []
    for seed in SEEDS:
        content = git_file(
            BASELINE_COMMIT,
            f"ml_model/experiments/all_rooms_revised/seed_{seed}/config.json",
        )
        seed_configs.append(json.loads(content))
    reference = seed_configs[0]
    for config in seed_configs[1:]:
        if config["model"] != reference["model"]:
            raise ValueError("Baseline model architecture varies between seeds")
        for key in ("batch_size", "epochs", "optimizer", "learning_rate",
                    "weight_decay", "loss", "scheduler", "augmentation",
                    "classification_threshold", "pos_weight"):
            if config["training"][key] != reference["training"][key]:
                raise ValueError(f"Baseline training setting differs across seeds: {key}")
    return split_bytes, reference


def load_training_data(split_rows: list[dict[str, str]]) -> dict:
    assignments = split_map(split_rows)
    train_windows, train_labels = [], []
    val_windows, val_labels = [], []
    source_info = []
    session_trial_counts = {}
    observed_split_keys = set()

    for room, person, relative_path in TRAINING_SOURCES:
        path = ROOT / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Missing baseline training source: {path}")
        with np.load(path, allow_pickle=False) as archive:
            required = {
                "X", "y", "y_binary", "trial_id", "source_csv",
                "window_start_sec", "window_end_sec",
            }
            missing = required - set(archive.files)
            if missing:
                raise ValueError(f"{path}: missing arrays {sorted(missing)}")
            data = {key: archive[key] for key in required}
        x = data["X"]
        if x.ndim != 3 or x.shape[1:] != (150, 56) or not np.isfinite(x).all():
            raise ValueError(f"{path}: expected finite (N,150,56) input")
        if not np.isin(data["y_binary"], [-1, 0, 1]).all():
            raise ValueError(f"{path}: unexpected binary labels")
        if any(len(data[key]) != len(x) for key in required - {"X"}):
            raise ValueError(f"{path}: input arrays have inconsistent lengths")

        trial_ids = data["trial_id"].astype(np.int64)
        sources = data["source_csv"].astype(str)
        labels = data["y_binary"].astype(np.int64)
        trials_in_session = set()
        for trial_id in np.unique(trial_ids):
            indices = np.flatnonzero(trial_ids == trial_id)
            source_names = np.unique(sources[indices])
            if len(source_names) != 1:
                raise ValueError(f"{path}: one trial maps to multiple raw CSVs")
            source = str(source_names[0])
            key = (room, person, source, str(int(trial_id)))
            if key not in assignments:
                raise ValueError(f"Trial is absent from the locked baseline split: {key}")
            observed_split_keys.add(key)
            trials_in_session.add(source)
            keep = indices[labels[indices] != -1]
            if not len(keep):
                continue
            if assignments[key] == "train":
                train_windows.append(x[keep].astype(np.float32))
                train_labels.append(labels[keep])
            else:
                val_windows.append(x[keep].astype(np.float32))
                val_labels.append(labels[keep])
        session_trial_counts[f"{room}/{person}"] = len(trials_in_session)
        source_info.append({
            "room": room,
            "person": person,
            "path": relative_path,
            "sha256": sha256(path),
            "trials": len(trials_in_session),
            "windows": int(len(x)),
            "ambiguous_windows": int(np.sum(labels == -1)),
        })

    if set(session_trial_counts) != {
        "lab_n207/person_m", "corridor/person_m",
        "office_room/person_f", "office_room/person_m",
    }:
        raise AssertionError("Training source inventory differs from all_rooms_revised")
    if observed_split_keys != set(assignments):
        missing = sorted(set(assignments) - observed_split_keys)
        raise ValueError(f"Training datasets are missing locked split trials: {missing[:5]}")
    for key in assignments:
        room, person, _, _ = key
        if f"{room}/{person}" not in session_trial_counts:
            raise ValueError(f"Locked split contains an unexpected source: {key}")

    x_train = np.concatenate(train_windows)
    y_train = np.concatenate(train_labels).astype(np.int64)
    x_val = np.concatenate(val_windows)
    y_val = np.concatenate(val_labels).astype(np.int64)
    observed_pos_weight = float(np.sum(y_train == 0) / np.sum(y_train == 1))
    configured_pos_weight = float(
        json.loads(git_file(
            BASELINE_COMMIT,
            "ml_model/experiments/all_rooms_revised/seed_42/config.json",
        ))["training"]["pos_weight"]
    )
    if not math.isclose(observed_pos_weight, configured_pos_weight, rel_tol=1e-10):
        raise ValueError(
            "Current baseline datasets do not reproduce the saved training "
            f"pos_weight. Expected {configured_pos_weight}, got {observed_pos_weight}"
        )
    if len(np.unique(y_train)) != 2 or len(np.unique(y_val)) != 2:
        raise ValueError("Both train and validation must contain both classes")

    return {
        "X_train": x_train,
        "y_train": y_train,
        "X_val": x_val,
        "y_val": y_val,
        "observed_pos_weight": observed_pos_weight,
        "sources": source_info,
        "session_trial_counts": session_trial_counts,
        "split_counts": {
            "train_trials": sum(value == "train" for value in assignments.values()),
            "validation_trials": sum(value == "validation" for value in assignments.values()),
        },
    }


def make_selector(method: str):
    selector_type = METHODS[method]
    return selector_type(k=FEATURE_DIM)


def transform_windows(method: str, selector, windows: np.ndarray) -> np.ndarray:
    if method == "manual_variance":
        indices = np.asarray(selector.selected_idx, dtype=np.int64)
        if indices.shape != (FEATURE_DIM,):
            raise ValueError("Manual variance selector did not select 12 channels")
        return windows[:, :, indices].astype(np.float32)
    flattened = windows.reshape(-1, 56)
    transformed = selector.transform(flattened)
    result = transformed.reshape(len(windows), windows.shape[1], FEATURE_DIM)
    if not np.isfinite(result).all():
        raise ValueError(f"{method} produced non-finite features")
    return result.astype(np.float32)


def validation_metrics(model, x_val: np.ndarray, y_val: np.ndarray,
                       batch_size: int, device: torch.device) -> dict:
    probabilities, targets = [], []
    val_loader = loader(x_val, y_val, batch_size, False)
    model.eval()
    with torch.no_grad():
        for xb, yb in val_loader:
            logits = model(xb.to(device))
            probabilities.extend(torch.sigmoid(logits).cpu().numpy().tolist())
            targets.extend(yb.numpy().tolist())
    target = np.asarray(targets, dtype=np.int64)
    predicted = np.asarray(probabilities) >= 0.5
    tp = int(np.sum(predicted & (target == 1)))
    fp = int(np.sum(predicted & (target == 0)))
    tn = int(np.sum(~predicted & (target == 0)))
    fn = int(np.sum(~predicted & (target == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": 0.5,
        "accuracy": (tp + tn) / max(tp + fp + tn + fn, 1),
        "precision": precision,
        "recall": recall,
        "f1": (2 * precision * recall / (precision + recall)
               if precision + recall else 0.0),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def train_seed(
    method: str,
    seed: int,
    output: Path,
    selector,
    scaler: StandardScaler,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    baseline_config: dict,
    split_sha256: str,
    sources: list[dict],
    selector_warnings: list[str],
) -> dict:
    train_cfg = copy.deepcopy(baseline_config["training"])
    model_cfg = copy.deepcopy(baseline_config["model"])
    model_cfg["in_channels"] = FEATURE_DIM
    train_cfg["random_seed"] = seed
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seed_dir = output / method / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=False)
    selector_path = seed_dir / "selector.joblib"
    scaler_path = seed_dir / "scaler.joblib"
    joblib.dump(selector, selector_path)
    joblib.dump(scaler, scaler_path)

    train_loader = loader(x_train, y_train, train_cfg["batch_size"], True)
    val_loader = loader(x_val, y_val, train_cfg["batch_size"], False)
    model = CNN1D_GRU_FallDetector(model_config=model_cfg).to(device)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [train_cfg["pos_weight"]], dtype=torch.float32, device=device
        )
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=train_cfg["epochs"]
    )

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    log_path = seed_dir / "training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "validation_loss", "learning_rate"])
        for epoch in range(1, train_cfg["epochs"] + 1):
            model.train()
            train_loss = 0.0
            for xb, yb in train_loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(yb)
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for xb, yb in val_loader:
                    val_loss += criterion(
                        model(xb.to(device)), yb.to(device)
                    ).item() * len(yb)
            train_loss /= len(y_train)
            val_loss /= len(y_val)
            scheduler.step()
            writer.writerow([
                epoch, train_loss, val_loss, optimizer.param_groups[0]["lr"]
            ])
            handle.flush()
            if val_loss < best_loss:
                best_loss = val_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())
                torch.save(best_state, seed_dir / "best_model.pt")
            print(
                f"{method} seed={seed} epoch={epoch}/{train_cfg['epochs']} "
                f"train={train_loss:.5f} val={val_loss:.5f}",
                flush=True,
            )

    if best_state is None:
        raise RuntimeError(f"No best checkpoint produced for {method}, seed {seed}")
    model.load_state_dict(best_state)
    val_metrics = validation_metrics(
        model, x_val, y_val, train_cfg["batch_size"], device
    )
    config = {
        "source_baseline_commit": BASELINE_COMMIT,
        "source_baseline_config": BASELINE_CONFIG,
        "method": method,
        "feature_dimensions": FEATURE_DIM,
        "selector_fit_scope": "training_trials_only",
        "scaler_fit_scope": "training_windows_only_after_feature_transform",
        "split_source": str((output / "split_assignments.csv").resolve()),
        "split_sha256": split_sha256,
        "model": model_cfg,
        "training": train_cfg,
        "preprocessing": baseline_config["preprocessing"],
        "split": baseline_config["split"],
        "validation": {
            "best_epoch": best_epoch,
            "best_loss": best_loss,
            "metrics_at_0_5": val_metrics,
            "window_count": int(len(y_val)),
        },
        "sources": sources,
        "selector_warnings": selector_warnings,
        "inference_normalization": "none",
        "global_amplitude_normalization": False,
    }
    config_path = seed_dir / "config.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "method": method,
        "seed": seed,
        "input_shape": [150, FEATURE_DIM],
        "channel_order": "method-specific transform saved in selector.joblib",
        "selector_file": selector_path.name,
        "selector_sha256": sha256(selector_path),
        "scaler_file": scaler_path.name,
        "scaler_sha256": sha256(scaler_path),
        "weights_file": "best_model.pt",
        "weights_sha256": sha256(seed_dir / "best_model.pt"),
        "config_file": config_path.name,
        "config_sha256": sha256(config_path),
        "training_log_file": log_path.name,
        "training_log_sha256": sha256(log_path),
        "split_sha256": split_sha256,
        "preprocessing": baseline_config["preprocessing"],
        "global_amplitude_normalization": False,
        "model": model_cfg,
    }
    (seed_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"Finished {method} seed={seed}, best_epoch={best_epoch}, "
        f"validation_loss={best_loss:.6f}, weights_sha256={manifest['weights_sha256']}",
        flush=True,
    )
    return {
        "method": method,
        "seed": seed,
        "directory": str(seed_dir.relative_to(ROOT)),
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "validation_metrics": val_metrics,
        "weights_sha256": manifest["weights_sha256"],
    }


def score_predictions(prediction_path: Path, events_path: Path,
                      threshold: float, output_path: Path) -> dict:
    log_path = output_path.with_suffix(".log")
    command = [
        sys.executable,
        "-m",
        "live_continuous.score_events",
        "--predictions",
        str(prediction_path),
        "--events",
        str(events_path),
        "--threshold",
        str(threshold),
        "--cooldown-sec",
        "4",
        "--detection-delay-sec",
        "2",
        "--output",
        str(output_path),
    ]
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    log_path.write_text(
        f"$ {' '.join(command)}\n\n{result.stdout}\n{result.stderr}",
        encoding="utf-8",
    )
    if result.returncode:
        raise RuntimeError(
            f"Event scoring failed for {prediction_path}. See {log_path}\n"
            f"{result.stderr}"
        )
    return json.loads(output_path.read_text(encoding="utf-8"))


def prediction_coverage(path: Path) -> dict:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    valid = sum(row["quality"] == "ok" for row in rows)
    return {
        "total_windows": len(rows),
        "valid_windows": valid,
        "valid_window_coverage_pct": 100 * valid / len(rows) if rows else None,
    }


def pooled_metrics(session_results: list[dict]) -> dict:
    totals = {
        "fall_events": 0,
        "detected_fall_events": 0,
        "false_alarms": 0,
        "nonfall_hours": 0.0,
        "quality_passed_coverage_sec": 0.0,
        "total_windows": 0,
        "valid_windows": 0,
    }
    for row in session_results:
        report = row["event_report"]
        coverage = row["coverage"]
        totals["fall_events"] += report["fall_events"]
        totals["detected_fall_events"] += report["detected_fall_events"]
        totals["false_alarms"] += report["false_alarms"]
        totals["nonfall_hours"] += report["nonfall_hours"]
        totals["quality_passed_coverage_sec"] += report["quality_passed_coverage_sec"]
        totals["total_windows"] += coverage["total_windows"]
        totals["valid_windows"] += coverage["valid_windows"]
    totals["event_recall"] = (
        totals["detected_fall_events"] / totals["fall_events"]
        if totals["fall_events"] else None
    )
    totals["false_alarms_per_nonfall_hour"] = (
        totals["false_alarms"] / totals["nonfall_hours"]
        if totals["nonfall_hours"] else None
    )
    totals["valid_window_coverage_pct"] = (
        100 * totals["valid_windows"] / totals["total_windows"]
        if totals["total_windows"] else None
    )
    return totals


def summarize_seed_metrics(seed_results: list[dict]) -> dict:
    metric_names = (
        "event_recall",
        "false_alarms",
        "false_alarms_per_nonfall_hour",
        "valid_window_coverage_pct",
    )
    result = {}
    for metric in metric_names:
        values = [row[metric] for row in seed_results if row[metric] is not None]
        result[metric] = {
            "mean": mean(values) if values else None,
            "population_std": pstdev(values) if len(values) > 1 else (
                0.0 if values else None
            ),
            "values_by_seed": {
                str(row["seed"]): row[metric] for row in seed_results
            },
        }
    result["detected_events_by_seed"] = {
        str(row["seed"]): {
            "detected": row["detected_fall_events"],
            "total": row["fall_events"],
        }
        for row in seed_results
    }
    return result


def stream_feature_predictions(
    method: str | None,
    selector,
    scaler: StandardScaler | None,
    model,
    csv_path: Path,
    prediction_path: Path,
    model_hash: str,
    method_metadata: dict,
) -> dict:
    stream = StreamPreprocessor(
        startup_sec=2.0,
        min_rate_hz=30.0,
        max_gap_sec=0.15,
        norm_mode="none",
        butter_cutoff_hz=10.0,
    )
    origin_us = None
    all_windows = []
    for packet in unwrap_timestamps(read_csv(csv_path)):
        if origin_us is None:
            origin_us = packet.timestamp_us
        all_windows.extend(stream.push(packet))
    if not all_windows or origin_us is None:
        raise ValueError(f"No CSI windows produced from {csv_path}")

    valid_indices = [i for i, window in enumerate(all_windows) if window.valid]
    probabilities: dict[int, float] = {}
    device = torch.device("cpu")
    if method is None:
        model.eval()
        for start in range(0, len(valid_indices), 128):
            chunk_indices = valid_indices[start:start + 128]
            batch = np.stack([all_windows[i].values for i in chunk_indices]).astype(np.float32)
            with torch.no_grad():
                probs = [model.probability(window) for window in batch]
            probabilities.update(zip(chunk_indices, probs))
    else:
        model.eval()
        valid_windows = np.stack([all_windows[i].values for i in valid_indices])
        feature_windows = transform_windows(method, selector, valid_windows)
        scaled = scaler.transform(
            feature_windows.reshape(-1, FEATURE_DIM)
        ).reshape(feature_windows.shape).astype(np.float32)
        for start in range(0, len(valid_indices), 128):
            chunk_indices = valid_indices[start:start + 128]
            batch = torch.from_numpy(
                scaled[start:start + len(chunk_indices)]
            ).to(device)
            with torch.no_grad():
                probs = torch.sigmoid(model(batch)).cpu().numpy()
            probabilities.update(
                (index, float(probability))
                for index, probability in zip(chunk_indices, probs)
            )

    prediction_path.parent.mkdir(parents=True, exist_ok=True)
    with prediction_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PREDICTION_FIELDS)
        writer.writeheader()
        for index, window in enumerate(all_windows):
            writer.writerow({
                "start_us": window.start_us,
                "end_us": window.end_us,
                "start_sec": round((window.start_us - origin_us) / 1e6, 6),
                "end_sec": round((window.end_us - origin_us) / 1e6, 6),
                "quality": window.reason,
                "real_rate_hz": round(window.real_rate_hz, 3),
                "max_gap_sec": round(window.max_gap_sec, 6),
                "probability": probabilities.get(index, ""),
            })
    sidecar = {
        "source_csv": str(csv_path.relative_to(ROOT)),
        "source_csv_sha256": sha256(csv_path),
        "model_sha256": model_hash,
        "butterworth_cutoff_hz": 10.0,
        "norm_mode": "none",
        "global_amplitude_normalization": False,
        "min_rate_hz": 30.0,
        "max_gap_sec": 0.15,
        "startup_sec": 2.0,
        "cooldown_sec": 4.0,
        "scoring_thresholds": list(SCORING_THRESHOLDS),
        **method_metadata,
    }
    prediction_path.with_suffix(".run.json").write_text(
        json.dumps(sidecar, indent=2), encoding="utf-8"
    )
    return prediction_coverage(prediction_path)


def session_paths() -> list[dict]:
    result = []
    for session, relative_csv in SESSION_INPUTS:
        csv_path = ROOT / relative_csv
        events_path = csv_path.parent / "events.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing CSI recording for {session}: {csv_path}")
        if not events_path.is_file():
            raise FileNotFoundError(f"Missing events.csv for {session}: {events_path}")
        with events_path.open(newline="", encoding="utf-8-sig") as handle:
            event_rows = list(csv.DictReader(handle))
        fall_events = sum(
            row["event_type"].strip().lower() == "fall" for row in event_rows
        )
        result.append({
            "session": session,
            "csv_path": csv_path,
            "events_path": events_path,
            "csv_sha256": sha256(csv_path),
            "events_sha256": sha256(events_path),
            "fall_events": fall_events,
        })
    return result


def evaluate_bundle(
    output: Path,
    method: str,
    seed: int,
    selector,
    scaler: StandardScaler,
    model,
    manifest: dict,
    sessions: list[dict],
) -> dict:
    seed_dir = output / method / f"seed_{seed}"
    per_session_by_threshold = {t: [] for t in SCORING_THRESHOLDS}
    for item in sessions:
        safe_name = item["session"].replace("/", "__")
        prediction_path = (
            output / "evaluation" / method / f"seed_{seed}"
            / f"{safe_name}_predictions.csv"
        )
        coverage = stream_feature_predictions(
            method,
            selector,
            scaler,
            model,
            item["csv_path"],
            prediction_path,
            manifest["weights_sha256"],
            {
                "method": method,
                "seed": seed,
                "selector_sha256": manifest["selector_sha256"],
                "scaler_sha256": manifest["scaler_sha256"],
                "model_type": "CNN1D_GRU",
            },
        )
        prediction_hash = sha256(prediction_path)
        for threshold in SCORING_THRESHOLDS:
            threshold_dir = (
                output / "evaluation" / method / f"seed_{seed}"
                / f"threshold_{threshold:g}"
            )
            report_path = threshold_dir / f"{safe_name}_events.json"
            event_report = score_predictions(
                prediction_path, item["events_path"], threshold, report_path
            )
            per_session_by_threshold[threshold].append({
                "session": item["session"],
                "source_csv": str(item["csv_path"].relative_to(ROOT)),
                "source_csv_sha256": item["csv_sha256"],
                "events_csv": str(item["events_path"].relative_to(ROOT)),
                "events_csv_sha256": item["events_sha256"],
                "prediction_csv": str(prediction_path.relative_to(ROOT)),
                "prediction_csv_sha256": prediction_hash,
                "event_report_path": str(report_path.relative_to(ROOT)),
                "event_report": event_report,
                "coverage": coverage,
            })

    return {
        "method": method,
        "seed": seed,
        "model_path": str(seed_dir.relative_to(ROOT)),
        "model_weights_sha256": manifest["weights_sha256"],
        "thresholds": {
            str(threshold): {
                **pooled_metrics(rows),
                "sessions": rows,
            }
            for threshold, rows in per_session_by_threshold.items()
        },
    }


def evaluate_runtime_baseline(output: Path, sessions: list[dict]) -> dict:
    artifact = ROOT / "live_continuous/artifacts/all_rooms_revised/seed_2026"
    manifest = json.loads((artifact / "manifest.json").read_text(encoding="utf-8"))
    if manifest["weights_sha256"] != (
        "b4231d0902d347d5412c3ffc646db9b4db8ed007000228b252e39c50bc023c63"
    ):
        raise ValueError("Runtime seed-2026 baseline hash differs from the verified artifact")
    records = {t: [] for t in SCORING_THRESHOLDS}
    for item in sessions:
        safe_name = item["session"].replace("/", "__")
        prediction_path = (
            output / "evaluation" / "runtime_baseline_seed_2026"
            / f"{safe_name}_predictions.csv"
        )
        command = [
            sys.executable,
            "-m",
            "live_continuous.run",
            "--replay",
            str(item["csv_path"]),
            "--model",
            str(artifact),
            "--output",
            str(prediction_path),
            "--threshold",
            "0.5",
            "--cooldown-sec",
            "4",
            "--min-rate-hz",
            "30",
            "--max-gap-sec",
            "0.15",
            "--norm-mode",
            "none",
        ]
        completed = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True
        )
        (prediction_path.parent / f"{safe_name}_replay.log").write_text(
            f"$ {' '.join(command)}\n\n{completed.stdout}\n{completed.stderr}",
            encoding="utf-8",
        )
        if completed.returncode:
            raise RuntimeError(
                f"Runtime baseline replay failed for {item['session']}: "
                f"{completed.stderr}"
            )
        sidecar_path = prediction_path.with_suffix(".run.json")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        if (
            sidecar["model_sha256"] != manifest["weights_sha256"]
            or sidecar["norm_mode"] != "none"
            or not math.isclose(float(sidecar["threshold"]), 0.5)
        ):
            raise ValueError(f"Runtime replay sidecar does not match fix baseline: {sidecar_path}")
        coverage = prediction_coverage(prediction_path)
        for threshold in SCORING_THRESHOLDS:
            report_path = (
                output / "evaluation" / "runtime_baseline_seed_2026"
                / f"threshold_{threshold:g}" / f"{safe_name}_events.json"
            )
            report = score_predictions(
                prediction_path, item["events_path"], threshold, report_path
            )
            records[threshold].append({
                "session": item["session"],
                "source_csv_sha256": item["csv_sha256"],
                "events_sha256": item["events_sha256"],
                "prediction_csv": str(prediction_path.relative_to(ROOT)),
                "prediction_csv_sha256": sha256(prediction_path),
                "run_metadata": sidecar,
                "event_report_path": str(report_path.relative_to(ROOT)),
                "event_report": report,
                "coverage": coverage,
            })
    return {
        "model": str(artifact.relative_to(ROOT)),
        "seed": 2026,
        "weights_sha256": manifest["weights_sha256"],
        "runner_default_threshold": 0.5,
        "runner_default_normalization": "none",
        "preprocessing": manifest["preprocessing"],
        "threshold_results": {
            str(threshold): {
                **pooled_metrics(rows),
                "sessions": rows,
            }
            for threshold, rows in records.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ml_model/feature_ablation_experiments"),
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify sources, locked split and runtime model without training or replay",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()) and not args.check_only:
        raise FileExistsError(
            f"Output directory is not empty. Choose a new path: {output}"
        )

    split_bytes, baseline_config = load_baseline()
    split_rows = read_split_rows(split_bytes)
    split_sha256 = hashlib.sha256(split_bytes).hexdigest()
    datasets = load_training_data(split_rows)
    sessions = session_paths()
    group_report = json.loads(
        (ROOT / "data_sessions/event_report_50_new.json").read_text(encoding="utf-8")
    )
    annotated_falls = sum(item["fall_events"] for item in sessions)
    if annotated_falls != group_report["fall_events"]:
        raise ValueError(
            "The seven-session annotations do not match the group report: "
            f"{annotated_falls} != {group_report['fall_events']} falls"
        )
    runtime_manifest = json.loads(
        (ROOT / "live_continuous/artifacts/all_rooms_revised/seed_2026/manifest.json")
        .read_text(encoding="utf-8")
    )
    report_seed42_hash = json.loads(
        (ROOT / "live_continuous/artifacts/all_rooms_revised/seed_42/manifest.json")
        .read_text(encoding="utf-8")
    )["weights_sha256"]
    if report_seed42_hash != (
        "7f5e96dd78242c9e9e9f9f5787a005691401d3dba0082888564686a4273cc00d"
    ):
        raise ValueError("Report seed-42 artifact hash differs from the recorded model")

    print(
        f"Locked split {BASELINE_COMMIT}:{BASELINE_SPLIT} "
        f"sha256={split_sha256} counts={datasets['split_counts']}"
    )
    print(
        f"Training windows train={len(datasets['y_train'])}, "
        f"validation={len(datasets['y_val'])}, "
        f"pos_weight={datasets['observed_pos_weight']:.12f}"
    )
    print(
        "Runtime baseline seed=2026 "
        f"sha256={runtime_manifest['weights_sha256']} "
        "default threshold=0.5 normalization=none"
    )
    print(
        "Group-report baseline seed=42 "
        f"sha256={report_seed42_hash} scorer threshold=0.48"
    )
    for session in sessions:
        print(
            f"Session verified: {session['session']} "
            f"CSI sha256={session['csv_sha256']}"
        )
    if args.check_only:
        print("Checks passed. No model was trained and no session was replayed.")
        return

    output.mkdir(parents=True, exist_ok=True)
    (output / "split_assignments.csv").write_bytes(split_bytes)
    (output / "split_provenance.json").write_text(
        json.dumps({
            "source_commit": BASELINE_COMMIT,
            "source_path": BASELINE_SPLIT,
            "sha256": split_sha256,
            "matches_existing_cutoff_sweep_assignment": True,
            "assignment_count": len(split_rows),
        }, indent=2),
        encoding="utf-8",
    )

    x_train = datasets["X_train"]
    y_train = datasets["y_train"]
    x_val = datasets["X_val"]
    y_val = datasets["y_val"]
    seed_training_results = []
    for method in METHODS:
        selector = make_selector(method)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            selector.fit(x_train, y_train)
        warning_text = [str(item.message) for item in captured]
        for message in warning_text:
            print(f"Selector warning for {method}: {message}", file=sys.stderr)
        transformed_train = transform_windows(method, selector, x_train)
        transformed_val = transform_windows(method, selector, x_val)
        scaler = StandardScaler().fit(transformed_train.reshape(-1, FEATURE_DIM))
        x_train_scaled = scaler.transform(
            transformed_train.reshape(-1, FEATURE_DIM)
        ).reshape(transformed_train.shape).astype(np.float32)
        x_val_scaled = scaler.transform(
            transformed_val.reshape(-1, FEATURE_DIM)
        ).reshape(transformed_val.shape).astype(np.float32)
        method_results = []
        for seed in SEEDS:
            result = train_seed(
                method,
                seed,
                output,
                selector,
                scaler,
                x_train_scaled,
                y_train,
                x_val_scaled,
                y_val,
                baseline_config,
                split_sha256,
                datasets["sources"],
                warning_text,
            )
            result["selector_warnings"] = warning_text
            method_results.append(result)
        seed_training_results.extend(method_results)

    all_evaluations = []
    for method in METHODS:
        for seed in SEEDS:
            seed_dir = output / method / f"seed_{seed}"
            manifest = json.loads((seed_dir / "manifest.json").read_text(encoding="utf-8"))
            selector = joblib.load(seed_dir / manifest["selector_file"])
            scaler = joblib.load(seed_dir / manifest["scaler_file"])
            model_config = manifest["model"]
            model = CNN1D_GRU_FallDetector(model_config=model_config)
            state = torch.load(
                seed_dir / manifest["weights_file"],
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(state)
            model.eval()
            all_evaluations.append(
                evaluate_bundle(
                    output, method, seed, selector, scaler, model, manifest, sessions
                )
            )

    runtime_baseline = evaluate_runtime_baseline(output, sessions)
    feature_summaries = {}
    for method in METHODS:
        feature_summaries[method] = {}
        for threshold in SCORING_THRESHOLDS:
            seed_rows = []
            for result in all_evaluations:
                if result["method"] != method:
                    continue
                seed_metrics = result["thresholds"][str(threshold)]
                seed_rows.append({"seed": result["seed"], **seed_metrics})
            feature_summaries[method][str(threshold)] = {
                "across_seed_summary": summarize_seed_metrics(seed_rows),
                "per_seed": seed_rows,
            }

    report = {
        "schema_version": 1,
        "experiment": "12-dimensional feature selection and extraction ablation",
        "methods": {
            "manual_variance": "select 12 highest-variance raw subcarriers",
            "pca": "PCA extraction to 12 components",
            "ica": "FastICA extraction to 12 components",
        },
        "model_architecture_modified": False,
        "training_protocol": {
            "baseline_reference": f"{BASELINE_COMMIT}:{BASELINE_CONFIG}",
            "sources": datasets["sources"],
            "split_source": str((output / "split_assignments.csv").relative_to(ROOT)),
            "split_sha256": split_sha256,
            "split_counts": datasets["split_counts"],
            "session_trial_counts": datasets["session_trial_counts"],
            "training_seeds": list(SEEDS),
            "training_window_count": int(len(y_train)),
            "validation_window_count": int(len(y_val)),
            "pos_weight": datasets["observed_pos_weight"],
            "model_config": {
                **baseline_config["model"],
                "in_channels": FEATURE_DIM,
            },
            "training_config": {
                **baseline_config["training"],
                "random_seed": "42, 12345, 2026",
            },
            "selector_fit_scope": "training_trials_only",
            "scaler_fit_scope": "training_windows_only_after_feature_transform",
            "global_amplitude_normalization": False,
            "feature_scaler": "StandardScaler, fit on training windows only",
        },
        "runtime_fix_baseline": {
            "model": "live_continuous/artifacts/all_rooms_revised/seed_2026",
            "seed": 2026,
            "weights_sha256": runtime_manifest["weights_sha256"],
            "runner": "run_live_esp.py and run_replay_file.py",
            "default_threshold": 0.5,
            "normalization_mode": "none",
            "threshold_evaluation": runtime_baseline["threshold_results"],
        },
        "group_report_baseline": {
            "model": group_report["model"],
            "seed": 42,
            "weights_sha256": report_seed42_hash,
            "threshold": group_report["threshold"],
            "cooldown_sec": group_report["cooldown_sec"],
            "detection_delay_sec": group_report["detection_delay_sec"],
            "fall_events": group_report["fall_events"],
            "detected_fall_events": group_report["detected_fall_events"],
            "event_recall": group_report["event_recall"],
            "false_alarms": group_report["false_alarms"],
            "false_alarms_per_nonfall_hour": group_report[
                "false_alarms_per_nonfall_hour"
            ],
            "source_report": "data_sessions/event_report_50_new.json",
            "note": "This report baseline is not the seed-2026 runtime model.",
        },
        "evaluation_protocol": {
            "sessions": [
                {
                    "session": item["session"],
                    "source_csv": str(item["csv_path"].relative_to(ROOT)),
                    "source_csv_sha256": item["csv_sha256"],
                    "events_csv": str(item["events_path"].relative_to(ROOT)),
                    "events_csv_sha256": item["events_sha256"],
                    "annotated_falls": item["fall_events"],
                }
                for item in sessions
            ],
            "fall_events_across_seven_sessions": annotated_falls,
            "quality_min_rate_hz": 30.0,
            "quality_max_gap_sec": 0.15,
            "window_sec": 1.5,
            "stride_sec": 0.25,
            "butterworth_cutoff_hz": 10.0,
            "normalization_mode": "none",
            "cooldown_sec": 4.0,
            "detection_delay_sec": 2.0,
            "scoring_thresholds": list(SCORING_THRESHOLDS),
            "primary_comparison_threshold": 0.48,
            "threshold_0_48_reason": "locked threshold used in the group-report event protocol",
            "threshold_0_5_reason": "default threshold in the fix live/replay runners",
            "test_sessions_are_retrospective": True,
        },
        "feature_methods": feature_summaries,
        "runtime_baseline_seed_2026": runtime_baseline,
        "training_runs": seed_training_results,
        "limitations": [
            "The seven evaluation sessions were already examined and selected for the group report, so these results are retrospective rather than independent test evidence.",
            "The historical group-report model is seed 42, while the fix runner default loads seed 2026. Their weight hashes differ and are recorded separately.",
            "The ablation holds the event threshold fixed at 0.48 for the primary group-report comparison and also reports 0.5 for the runtime-default operating point.",
            "The baseline trial split was recovered from the original all_rooms_revised commit and verified row-for-row against the existing fixed split file. No new split or fold was generated.",
        ],
    }
    report_path = output / "final_comparison.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved final comparison to {report_path}")


if __name__ == "__main__":
    main()
