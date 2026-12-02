"""Pick the alarm threshold of a CNN-GRU artifact from the TRIAL VALIDATION split
(not from the continuous test sessions).

Validation split = the same 20% of trials per session that ml_model/train_all_rooms.py held out
while training all_rooms_revised (stratified, split_seed 42). For every threshold 0.05..0.95
(step 0.01) the window-level recall, specificity, precision and F1 are computed, then:
  * Youden index  J = recall + specificity - 1  -> maximum = chosen threshold
  * F1 maximum (reported for comparison)

Run from the repo root (needs the four trial datasets as manual_labels/filtered_windows.npz):
    python ml_model/threshold.py \
        --dataset lab_n207 person_m <lab_n207_15win_cutoff10_revised npz> \
        --dataset corridor person_m <corridor_m_15win_cutoff10 npz> \
        --dataset office_room person_f <office_f_15win_cutoff10 npz> \
        --dataset office_room person_m <office_m_15win_cutoff10 npz>
Defaults: --artifact live_continuous/artifacts/all_rooms_revised/seed_42
          --output   ml_model/experiments/all_rooms_revised/seed_42/threshold_validation.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "ml_model"))
from config import MODEL_CONFIG  # noqa: E402
from model import CNN1D_GRU_FallDetector  # noqa: E402
from train_multiroom import load_session, select_rows  # noqa: E402


def split_all_sessions(sessions, split_seed, val_fraction):
    """Same per-session stratified trial split as ml_model/train_all_rooms.py."""
    from sklearn.model_selection import train_test_split
    train_refs, val_refs = [], []
    for s_idx, session in enumerate(sessions):
        labels = np.array([t["is_fall"] for t in session["trials"]], dtype=int)
        tr, va = train_test_split(np.arange(len(labels)), test_size=val_fraction,
                                  stratify=labels, random_state=split_seed)
        train_refs += [(s_idx, int(i)) for i in tr]
        val_refs += [(s_idx, int(i)) for i in va]
    return train_refs, val_refs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", nargs=3, action="append", required=True, metavar=("ROOM", "PERSON", "NPZ"))
    parser.add_argument("--artifact", type=Path, default=REPO / "live_continuous/artifacts/all_rooms_revised/seed_42")
    parser.add_argument("--output", type=Path,
                        default=REPO / "ml_model/experiments/all_rooms_revised/seed_42/threshold_validation.json")
    args = parser.parse_args()

    sessions = [load_session(r, p, Path(n)) for r, p, n in args.dataset]
    _, val_refs = split_all_sessions(sessions, 42, 0.2)
    x_val, y_val = select_rows(sessions, val_refs)

    w = np.load(args.artifact / "weights.npz")
    model = CNN1D_GRU_FallDetector(model_config=MODEL_CONFIG)
    model.load_state_dict({k: torch.tensor(w[k]) for k in w.files if not k.startswith("scaler_")})
    model.eval()
    x = ((x_val - w["scaler_mean"]) / w["scaler_scale"]).astype(np.float32)
    with torch.no_grad():
        prob = torch.sigmoid(model(torch.tensor(x))).numpy().ravel()

    curve = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        pred = prob >= t
        tp = int((pred & (y_val == 1)).sum()); fp = int((pred & (y_val == 0)).sum())
        fn = int((~pred & (y_val == 1)).sum()); tn = int((~pred & (y_val == 0)).sum())
        rec = tp / (tp + fn); spec = tn / (tn + fp); prec = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        curve.append({"threshold": float(t), "recall": rec, "specificity": spec, "precision": prec,
                      "f1": f1, "youden_j": rec + spec - 1, "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    youden = max(curve, key=lambda r: r["youden_j"])
    f1best = max(curve, key=lambda r: r["f1"])
    result = {"model": args.artifact.resolve().relative_to(REPO).as_posix(),
              "data": "trial validation split (20% of trials per session, stratified, split_seed 42) of "
                      "lab_n207 revised + corridor_m + office_f + office_m",
              "validation_windows": int(len(y_val)), "validation_fall_windows": int(y_val.sum()),
              "method": "threshold with the maximum Youden index J = recall + specificity - 1",
              "chosen_threshold": youden["threshold"], "youden": youden, "f1_max": f1best, "curve": curve}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Youden: threshold {youden['threshold']:.2f} (J {youden['youden_j']:.4f}, recall {youden['recall']:.3f}, "
          f"specificity {youden['specificity']:.3f}); F1-max: {f1best['threshold']:.2f}; -> {args.output}")


if __name__ == "__main__":
    main()
