"""Train CNN-GRU on all available clean room datasets combined (Pooled Multiroom).

Combines lab_n207, corridor, and office_room (person_f and person_m).
Splits trials within each session into 80% train / 20% validation.
Scaler is fitted strictly on training data only.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import MODEL_CONFIG, PREPROCESSING_CONFIG, TRAINING_CONFIG
from cross_validate import binary_metrics, loader, predict, set_seed
from model import CNN1D_GRU_FallDetector
from train_multiroom import load_session, scale_windows, select_rows


def split_all_sessions(sessions: list[dict], split_seed: int, val_fraction: float):
    train_refs, val_refs = [], []
    for s_idx, session in enumerate(sessions):
        trials = session["trials"]
        labels = np.array([t["is_fall"] for t in trials], dtype=int)
        train_idx, val_idx = train_test_split(
            np.arange(len(trials)), test_size=val_fraction,
            stratify=labels, random_state=split_seed
        )
        train_refs.extend((s_idx, int(i)) for i in train_idx)
        val_refs.extend((s_idx, int(i)) for i in val_idx)
    return train_refs, val_refs


def train_seed(seed: int, output: Path, sessions: list[dict],
               train_refs: list[tuple[int, int]], val_refs: list[tuple[int, int]],
               scaler: StandardScaler, x_train: np.ndarray, y_train: np.ndarray,
               x_val: np.ndarray, y_val: np.ndarray, args: argparse.Namespace) -> dict:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_dir = output / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    train_loader = loader(x_train, y_train, args.batch_size, True)
    val_loader = loader(x_val, y_val, args.batch_size, False)

    positive = int(np.sum(y_train == 1))
    negative = int(np.sum(y_train == 0))
    pos_weight = negative / positive

    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )
    model = CNN1D_GRU_FallDetector(model_config=MODEL_CONFIG).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_loss = float("inf")
    best_epoch = 0
    best_state = None
    log_path = seed_dir / "training_log.csv"

    with log_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "validation_loss", "learning_rate"])
        for epoch in range(1, args.epochs + 1):
            model.train()
            train_losses = []
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                optimizer.zero_grad()
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.item()))

            scheduler.step()
            model.eval()
            val_losses = []
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    val_losses.append(float(criterion(model(batch_x), batch_y).item()))

            t_loss = float(np.mean(train_losses))
            v_loss = float(np.mean(val_losses))
            lr = float(scheduler.get_last_lr()[0])
            writer.writerow([epoch, t_loss, v_loss, lr])

            if v_loss < best_loss:
                best_loss = v_loss
                best_epoch = epoch
                best_state = copy.deepcopy(model.state_dict())

    torch.save(best_state, seed_dir / "best_model.pt")
    model.load_state_dict(best_state)

    # Evaluate validation metrics
    val_probs, val_targets = predict(model, val_loader, device)
    val_metrics = binary_metrics(val_targets, val_probs, args.threshold)

    config = {
        "data": {
            "source": sessions[0]["path"],
            "sources": [s["path"] for s in sessions],
            "label_rule": "manual fall interval: overlap >= 0.5s -> 1; zero overlap -> 0; partial overlap below 0.5s -> ambiguous/excluded",
            "split_source": str((output / "split_assignments.csv").resolve()),
        },
        "preprocessing": copy.deepcopy(PREPROCESSING_CONFIG),
        "model": copy.deepcopy(MODEL_CONFIG),
        "training": {
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "optimizer": "AdamW",
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "loss": "BCEWithLogitsLoss",
            "scheduler": "CosineAnnealingLR",
            "augmentation": False,
            "classification_threshold": args.threshold,
            "random_seed": seed,
            "pos_weight": pos_weight,
        },
        "split": {
            "train_rooms": sorted(list({s["room"] for s in sessions})),
            "validation_fraction_per_session": args.val_fraction,
            "split_seed": args.split_seed,
            "held_out_test_room": None,
        },
        "results": {
            "best_epoch": best_epoch,
            "best_val_loss": best_loss,
            "validation_metrics": val_metrics,
        },
    }
    (seed_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[Seed {seed}] Best Epoch: {best_epoch}, Val Loss: {best_loss:.4f}, Val F1: {val_metrics['fall_f1']:.3f}, Recall: {val_metrics['fall_recall']:.3f}")
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "val_metrics": val_metrics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", action="append", nargs=3, required=True,
                        metavar=("ROOM", "PERSON", "NPZ"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 12345, 2026])
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=TRAINING_CONFIG["epochs"])
    parser.add_argument("--batch-size", type=int, default=TRAINING_CONFIG["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=TRAINING_CONFIG["learning_rate"])
    parser.add_argument("--weight-decay", type=float, default=TRAINING_CONFIG["weight_decay"])
    parser.add_argument("--threshold", type=float, default=TRAINING_CONFIG["classification_threshold"])
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()

    sessions = [load_session(room, person, Path(path)) for room, person, path in args.session]
    train_refs, val_refs = split_all_sessions(sessions, args.split_seed, args.val_fraction)

    train_set, val_set = set(train_refs), set(val_refs)
    assignments = []
    for s_idx, session in enumerate(sessions):
        for t_idx, trial in enumerate(session["trials"]):
            split = "train" if (s_idx, t_idx) in train_set else "validation"
            assignments.append({
                "room": session["room"],
                "person": session["person"],
                "source_csv": trial["source_csv"],
                "trial_id": trial["trial_id"],
                "is_fall_trial": trial["is_fall"],
                "split": split,
            })

    print("=== Pooled All-Rooms Dataset Summary ===")
    for s in sessions:
        train_count = sum(a["split"] == "train" and a["room"] == s["room"] and a["person"] == s["person"] for a in assignments)
        val_count = sum(a["split"] == "validation" and a["room"] == s["room"] and a["person"] == s["person"] for a in assignments)
        print(f"  {s['room']}/{s['person']}: Train Trials={train_count}, Val Trials={val_count}, Usable Windows={len(s['X'])}")

    if args.check_only:
        print("\nCheck complete; no model was trained.")
        return

    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "split_assignments.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(assignments[0].keys()))
        writer.writeheader()
        writer.writerows(assignments)

    train_x, train_y = select_rows(sessions, train_refs)
    val_x, val_y = select_rows(sessions, val_refs)

    scaler = StandardScaler().fit(train_x.reshape(-1, 56))
    joblib.dump(scaler, args.output / "v1_scaler.joblib")
    train_x, val_x = scale_windows(scaler, train_x), scale_windows(scaler, val_x)

    print(f"\nTotal Train Windows: {len(train_y)} | Total Validation Windows: {len(val_y)}")
    print("Scaler fitted strictly on training data only.\n")

    runs = [
        train_seed(seed, args.output, sessions, train_refs, val_refs,
                   scaler, train_x, train_y, val_x, val_y, args)
        for seed in args.seeds
    ]

    best_run = min(runs, key=lambda r: r["best_validation_loss"])
    report = {
        "experiment_type": "pooled_all_rooms_combined",
        "rooms": sorted(list({s["room"] for s in sessions})),
        "split_seed": args.split_seed,
        "training_seeds": args.seeds,
        "threshold": args.threshold,
        "selected_seed": best_run["seed"],
        "runs": runs,
    }
    report_path = args.output / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[SUCCESS] Training finished! Best Seed: {best_run['seed']}")
    print(f"Saved: {report_path.resolve()}")


if __name__ == "__main__":
    main()

