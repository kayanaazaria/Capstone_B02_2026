"""Train the existing CNN-GRU with optional whole-room held-out evaluation.

Run from the repository root: python ml_model/train_multiroom.py --help
Each --session supplies one room/person manual-label NPZ. When --test-room is
provided, its trials stay outside training, validation, scaler fitting, and
checkpoint selection. Otherwise, each supplied session is split by complete
trials into training and validation.
"""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import MODEL_CONFIG, PREPROCESSING_CONFIG, TRAINING_CONFIG
from cross_validate import binary_metrics, loader, predict, set_seed
from model import CNN1D_GRU_FallDetector


REQUIRED = {
    "X", "y", "y_binary", "trial_id", "source_csv",
    "window_start_sec", "window_end_sec", "min_fall_overlap_sec",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_session(room: str, person: str, path: Path,
                 butter_cutoff_hz: float) -> dict:
    with np.load(path, allow_pickle=False) as saved:
        missing = REQUIRED - set(saved.files)
        if missing:
            raise ValueError(f"{path}: missing {sorted(missing)}")
        data = {key: saved[key] for key in REQUIRED}

    x = data["X"]
    if x.ndim != 3 or x.shape[1:] != (150, 56) or not np.isfinite(x).all():
        raise ValueError(f"{path}: expected finite (N, 150, 56) filtered CSI")
    if any(len(data[key]) != len(x) for key in REQUIRED - {"X", "min_fall_overlap_sec"}):
        raise ValueError(f"{path}: array lengths disagree")
    if not np.isin(data["y_binary"], [-1, 0, 1]).all():
        raise ValueError(f"{path}: unexpected binary labels")
    if not np.isclose(float(data["min_fall_overlap_sec"]), 0.5):
        raise ValueError(f"{path}: expected the 0.5-second overlap label rule")
    if np.any(data["window_end_sec"] <= data["window_start_sec"]):
        raise ValueError(f"{path}: invalid window times")

    manifest_path = path.parent.parent / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"{path}: missing preprocessing manifest")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    keys = {
        "butter_cutoff_hz": "butterworth_cutoff_hz",
        "butter_order": "butterworth_order",
        "dc_ema_tau_sec": "dc_ema_tau_sec",
        "window_sec": "window_sec",
        "stride_sec": "stride_sec",
    }
    for actual_key, config_key in keys.items():
        expected = (
            butter_cutoff_hz
            if config_key == "butterworth_cutoff_hz"
            else PREPROCESSING_CONFIG[config_key]
        )
        if not np.isclose(float(manifest[actual_key]), float(expected)):
            raise ValueError(
                f"{path}: {actual_key}={manifest[actual_key]} differs from "
                f"expected {expected}"
            )
    if manifest["filtered_window_shape"] != [150, 56]:
        raise ValueError(f"{path}: filtered window shape differs from baseline")

    excluded = int(np.sum(data["y_binary"] == -1))
    keep = data["y_binary"] != -1
    data = {key: value[keep] for key, value in data.items()
            if key != "min_fall_overlap_sec"}
    if not len(data["X"]):
        raise ValueError(f"{path}: no usable windows")
    data["X"] = data["X"].astype(np.float32)
    data["y_binary"] = data["y_binary"].astype(np.int64)
    data["trial_id"] = data["trial_id"].astype(np.int64)
    data["y"] = data["y"].astype(str)
    data["source_csv"] = data["source_csv"].astype(str)

    trials = []
    for trial_id in np.unique(data["trial_id"]):
        indices = np.flatnonzero(data["trial_id"] == trial_id)
        sources = np.unique(data["source_csv"][indices])
        activities = np.unique(data["y"][indices])
        if len(sources) != 1 or len(activities) != 1:
            raise ValueError(f"{path}: trial_id {trial_id} maps to multiple sources or activities")
        source, activity = str(sources[0]), str(activities[0])
        if not source.startswith(activity + "/"):
            raise ValueError(f"{path}: activity/source mismatch for {source}")
        is_fall = activity.startswith("fall_")
        positives = int(np.sum(data["y_binary"][indices] == 1))
        if is_fall and not positives:
            raise ValueError(f"{path}: fall trial {source} has no positive-labeled window")
        if not is_fall and positives:
            raise ValueError(f"{path}: non-fall trial {source} has positive labels")
        trials.append({"trial_id": int(trial_id), "source_csv": source,
                       "is_fall": is_fall, "indices": indices})
    data.update({"room": room, "person": person, "path": str(path.resolve()),
                 "sha256": sha256(path), "manifest": str(manifest_path.resolve()),
                 "excluded_ambiguous": excluded, "trials": trials})
    return data


def split_sessions(sessions: list[dict], train_rooms: set[str], test_room: str | None,
                   split_seed: int, val_fraction: float) -> tuple[list[dict], list[dict]]:
    train_refs, val_refs = [], []
    for session_index, session in enumerate(sessions):
        if session["room"] not in train_rooms:
            continue
        trials = session["trials"]
        labels = np.array([trial["is_fall"] for trial in trials], dtype=int)
        if min(np.bincount(labels, minlength=2)) < 2:
            raise ValueError(f"{session['room']}/{session['person']}: not enough trials per class")
        train_idx, val_idx = train_test_split(
            np.arange(len(trials)), test_size=val_fraction,
            stratify=labels, random_state=split_seed)
        train_refs.extend((session_index, int(i)) for i in train_idx)
        val_refs.extend((session_index, int(i)) for i in val_idx)
    if not train_refs or not val_refs:
        raise ValueError("Training and validation sets must both be nonempty")
    if test_room is not None and not any(s["room"] == test_room for s in sessions):
        raise ValueError("The held-out test room must have at least one session")
    return train_refs, val_refs


def select_rows(sessions: list[dict], refs: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    x = np.concatenate([sessions[s]["X"][sessions[s]["trials"][t]["indices"]]
                        for s, t in refs])
    y = np.concatenate([sessions[s]["y_binary"][sessions[s]["trials"][t]["indices"]]
                        for s, t in refs])
    return x, y


def scale_windows(scaler: StandardScaler, x: np.ndarray) -> np.ndarray:
    return scaler.transform(x.reshape(-1, 56)).reshape(x.shape).astype(np.float32)


def trial_summary(session: dict, probabilities: np.ndarray,
                  threshold: float) -> dict:
    y = session["y_binary"]
    predicted = probabilities >= threshold
    fall_trials = [t for t in session["trials"] if t["is_fall"]]
    nonfall_trials = [t for t in session["trials"] if not t["is_fall"]]
    detected = sum(bool(np.any(predicted[t["indices"]] &
                               (y[t["indices"]] == 1))) for t in fall_trials)
    false_alarm = sum(bool(np.any(predicted[t["indices"]])) for t in nonfall_trials)
    return {"fall_trials": len(fall_trials), "fall_trials_detected": detected,
            "fall_trial_recall": detected / len(fall_trials) if fall_trials else None,
            "nonfall_trials": len(nonfall_trials),
            "nonfall_trials_with_false_alarm": false_alarm}


def evaluate_test(seed_dir: Path, sessions: list[dict], test_room: str,
                  scaler: StandardScaler, model: torch.nn.Module,
                  device: torch.device, threshold: float, batch_size: int) -> dict:
    results = []
    all_targets, all_probabilities = [], []
    csv_path = seed_dir / "heldout_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["room", "person", "source_csv", "trial_id", "activity",
                         "window_start_sec", "window_end_sec", "y_binary",
                         "probability", "predicted_fall"])
        for session in sessions:
            if session["room"] != test_room:
                continue
            x = scale_windows(scaler, session["X"])
            probabilities, targets = predict(
                model, loader(x, session["y_binary"], batch_size, False), device)
            all_targets.append(targets)
            all_probabilities.append(probabilities)
            for i, probability in enumerate(probabilities):
                writer.writerow([
                    session["room"], session["person"], session["source_csv"][i],
                    int(session["trial_id"][i]), session["y"][i],
                    float(session["window_start_sec"][i]),
                    float(session["window_end_sec"][i]), int(targets[i]),
                    float(probability), bool(probability >= threshold),
                ])
            results.append({"room": session["room"], "person": session["person"],
                            "source": session["path"],
                            "window_metrics": binary_metrics(targets, probabilities, threshold),
                            "trial_metrics": trial_summary(session, probabilities, threshold)})
    y = np.concatenate(all_targets)
    probabilities = np.concatenate(all_probabilities)
    return {"room": test_room, "sessions": results,
            "pooled_window_metrics": binary_metrics(y, probabilities, threshold),
            "predictions_csv": str(csv_path.resolve())}


def train_seed(seed: int, output: Path, sessions: list[dict],
               train_refs: list[tuple[int, int]], val_refs: list[tuple[int, int]],
               test_room: str | None, scaler: StandardScaler, x_train: np.ndarray,
               y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray,
               args: argparse.Namespace, preprocessing: dict) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_dir = output / f"seed_{seed}"
    seed_dir.mkdir()
    train_loader = loader(x_train, y_train, args.batch_size, True)
    val_loader = loader(x_val, y_val, args.batch_size, False)
    positive = int(np.sum(y_train == 1))
    negative = int(np.sum(y_train == 0))
    if not positive or not negative or len(np.unique(y_val)) < 2:
        raise ValueError("Training and validation each need fall and non-fall windows")
    pos_weight = negative / positive
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    model = CNN1D_GRU_FallDetector(model_config=MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_loss, best_epoch, best_state = float("inf"), 0, None
    log_path = seed_dir / "training_log.csv"
    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "validation_loss", "learning_rate"])
        for epoch in range(1, args.epochs + 1):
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
                    yb = yb.to(device)
                    val_loss += criterion(model(xb.to(device)), yb).item() * len(yb)
            train_loss /= len(y_train)
            val_loss /= len(y_val)
            scheduler.step()
            writer.writerow([epoch, train_loss, val_loss, optimizer.param_groups[0]["lr"]])
            handle.flush()
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = copy.deepcopy(model.state_dict())
                torch.save(best_state, seed_dir / "best_model.pt")
            print(f"seed={seed} epoch={epoch:02d}/{args.epochs} "
                  f"train_loss={train_loss:.4f} val_loss={val_loss:.4f}", flush=True)

    model.load_state_dict(best_state)
    config = {
        "data": {"source": sessions[train_refs[0][0]]["path"],
                 "sources": [s["path"] for s in sessions if s["room"] != test_room],
                 "label_rule": "manual fall interval: overlap >= 0.5s -> 1; zero overlap -> 0; partial overlap below 0.5s -> ambiguous/excluded",
                 "held_out_room": test_room,
                 "split_source": str((output / "split_assignments.csv").resolve())},
        "preprocessing": preprocessing,
        "model": MODEL_CONFIG,
        "training": {**TRAINING_CONFIG, "random_seed": seed,
                     "pos_weight": pos_weight, "epochs": args.epochs,
                     "batch_size": args.batch_size,
                     "learning_rate": args.learning_rate,
                     "weight_decay": args.weight_decay,
                     "classification_threshold": args.threshold},
        "split": {"train_rooms": sorted({sessions[s]["room"] for s, _ in train_refs}),
                  "validation_fraction_per_session": args.val_fraction,
                  "split_seed": args.split_seed, "held_out_test_room": test_room},
        "results": {"best_epoch": best_epoch, "best_val_loss": best_loss},
    }
    (seed_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    result = {"seed": seed, "best_epoch": best_epoch,
              "best_validation_loss": best_loss, "pos_weight": pos_weight}
    if test_room is not None:
        result["heldout_test"] = evaluate_test(
            seed_dir, sessions, test_room, scaler, model,
            device, args.threshold, args.batch_size)
    (seed_dir / "heldout_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if test_room is not None:
        print(f"seed={seed} held-out {test_room}: "
              f"{result['heldout_test']['pooled_window_metrics']}", flush=True)
    else:
        print(f"seed={seed} best validation loss={best_loss:.6f}", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", action="append", nargs=3, required=True,
                        metavar=("ROOM", "PERSON", "NPZ"))
    parser.add_argument("--train-room", action="append", required=True,
                        help="Repeat for each room allowed in training/validation")
    parser.add_argument("--test-room",
                        help="Optional completely held-out room; omit to train on all supplied sessions")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 12345, 2026])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=TRAINING_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=TRAINING_CONFIG["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=TRAINING_CONFIG["learning_rate"])
    parser.add_argument("--weight-decay", type=float, default=TRAINING_CONFIG["weight_decay"])
    parser.add_argument("--threshold", type=float,
                        default=TRAINING_CONFIG["classification_threshold"])
    parser.add_argument("--butter-cutoff-hz", type=float,
                        default=PREPROCESSING_CONFIG["butterworth_cutoff_hz"])
    parser.add_argument("--check-only", action="store_true",
                        help="Verify sources and the fixed room/trial split without training")
    args = parser.parse_args()
    train_rooms = set(args.train_room)
    rooms = {room for room, _, _ in args.session}
    if len(train_rooms) != len(args.train_room) or not train_rooms or args.test_room in train_rooms:
        parser.error("Training rooms must be unique and cannot include the test room")
    expected_rooms = train_rooms | ({args.test_room} if args.test_room else set())
    if rooms != expected_rooms:
        parser.error(
            "Every supplied room must be a training room or the optional "
            "test room, and all must be supplied"
        )
    if len({(room, person) for room, person, _ in args.session}) != len(args.session):
        parser.error("Each room/person session must appear once")
    if len(set(args.seeds)) != len(args.seeds) or not args.seeds:
        parser.error("Seeds must be nonempty and unique")
    if not 0 < args.val_fraction < 0.5 or not 0 < args.threshold < 1:
        parser.error("Validation fraction and threshold must be within (0, 0.5) and (0, 1)")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Epochs and batch size must be positive")
    if not 0 < args.butter_cutoff_hz < PREPROCESSING_CONFIG["target_fs_hz"] / 2:
        parser.error("--butter-cutoff-hz must be below the preprocessing Nyquist rate")

    preprocessing = copy.deepcopy(PREPROCESSING_CONFIG)
    preprocessing["butterworth_cutoff_hz"] = args.butter_cutoff_hz
    sessions = [
        load_session(room, person, Path(path), args.butter_cutoff_hz)
        for room, person, path in args.session
    ]
    # A room split is meaningful only when its trials are genuinely distinct.
    hashes = [session["sha256"] for session in sessions]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Two supplied sessions have identical data files")
    train_refs, val_refs = split_sessions(
        sessions, train_rooms, args.test_room, args.split_seed, args.val_fraction)
    assignments = []
    train_set, val_set = set(train_refs), set(val_refs)
    for s, session in enumerate(sessions):
        for t, trial in enumerate(session["trials"]):
            split = "test" if args.test_room and session["room"] == args.test_room else (
                "train" if (s, t) in train_set else "validation")
            if split == "validation" and (s, t) not in val_set:
                raise AssertionError("Trial was not assigned to a split")
            assignments.append({"room": session["room"], "person": session["person"],
                                "source_csv": trial["source_csv"], "trial_id": trial["trial_id"],
                                "is_fall_trial": trial["is_fall"], "split": split})
    print("Room assignment:")
    for session in sessions:
        split_names = ("train", "validation", "test") if args.test_room else ("train", "validation")
        counts = {name: sum(a["split"] == name and a["room"] == session["room"]
                            and a["person"] == session["person"] for a in assignments)
                  for name in split_names}
        print(f"  {session['room']}/{session['person']}: {counts}; "
              f"usable_windows={len(session['X'])}, excluded_boundary={session['excluded_ambiguous']}")
    print(f"Model seeds: {args.seeds}; test room: {args.test_room or 'none'}; "
          f"threshold: {args.threshold}; Butterworth cutoff: "
          f"{args.butter_cutoff_hz:g} Hz")
    if args.check_only:
        print("Check complete; no model was trained or output directory created.")
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "split_assignments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(assignments[0]))
        writer.writeheader()
        writer.writerows(assignments)
    train_x, train_y = select_rows(sessions, train_refs)
    val_x, val_y = select_rows(sessions, val_refs)
    scaler = StandardScaler().fit(train_x.reshape(-1, 56))
    joblib.dump(scaler, args.output / "v1_scaler.joblib")
    train_x, val_x = scale_windows(scaler, train_x), scale_windows(scaler, val_x)
    print(f"Train windows={len(train_y)}; validation windows={len(val_y)}; "
          "scaler fitted on training windows only", flush=True)
    results = [train_seed(seed, args.output, sessions, train_refs, val_refs,
                          args.test_room, scaler, train_x, train_y,
                          val_x, val_y, args, preprocessing) for seed in args.seeds]
    report = {
        "experiment_type": (
            "multiroom_whole_room_held_out"
            if args.test_room else "multiroom_train_validation_only"
        ),
        "train_rooms": sorted(train_rooms), "test_room": args.test_room,
        "split_seed": args.split_seed, "training_seeds": args.seeds,
        "threshold": args.threshold, "training_only_scaler": True,
        "selection_metric": "validation_loss_on_training_rooms_only",
        "preprocessing": preprocessing,
        "sources": [{key: session[key] for key in ("room", "person", "path", "sha256",
                                                  "manifest", "excluded_ambiguous")}
                    for session in sessions],
        "split_assignments": str((args.output / "split_assignments.csv").resolve()),
        "scaler": str((args.output / "v1_scaler.joblib").resolve()),
        "runs": results,
        "selected_seed_by_training_room_validation_loss": min(
            results, key=lambda result: result["best_validation_loss"])["seed"],
        "note": (
            "No external sessions are used for fitting or model selection. "
            "When a held-out room is supplied, do not report it as untouched "
            "test after using it to select a seed or threshold."
        ),
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved: {report_path.resolve()}")


if __name__ == "__main__":
    main()
