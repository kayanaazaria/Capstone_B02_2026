"""Export the fixed-split 10 Hz checkpoint and its scaler on a training machine."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import torch


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def portable_dataset_path(source: str) -> str:
    parts = Path(source).parts
    if "preprocessing" in parts:
        return Path(*parts[parts.index("preprocessing"):]).as_posix()
    return Path(source).name


def export(experiment: Path, seed: int, output: Path) -> Path:
    seed_dir = experiment / f"seed_{seed}"
    config_path = seed_dir / "config.json"
    checkpoint = seed_dir / "best_model.pt"
    scaler_path = experiment / "v1_scaler.joblib"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model = config["model"]
    prep = config["preprocessing"]
    expected = (model["in_channels"], model["gru_num_layers"], model["bidirectional"],
                prep["butterworth_cutoff_hz"], prep["window_sec"], prep["stride_sec"],
                prep["target_samples"])
    if expected != (56, 1, False, 10.0, 1.5, 0.25, 150):
        raise ValueError(f"Checkpoint configuration is not the selected baseline: {expected}")
    if config["training"]["random_seed"] != seed:
        raise ValueError("Checkpoint seed does not match its directory")
    if config["data"]["label_rule"].find("overlap >= 0.5s") < 0:
        raise ValueError("Checkpoint does not record the manual overlap rule")

    scaler = joblib.load(scaler_path)
    if scaler.mean_.shape != (56,) or scaler.scale_.shape != (56,):
        raise ValueError("Expected a fitted 56-channel scaler")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arrays = {name: value.detach().numpy().astype(np.float32) for name, value in state.items()}
    arrays["scaler_mean"] = scaler.mean_.astype(np.float32)
    arrays["scaler_scale"] = scaler.scale_.astype(np.float32)

    target = output / f"seed_{seed}"
    target.mkdir(parents=True, exist_ok=True)
    weights_path = target / "weights.npz"
    np.savez_compressed(weights_path, **arrays)
    manifest = {
        "schema_version": 1,
        "seed": seed,
        "input_shape": [150, 56],
        "channel_order": [i for i in range(64) if i not in set(range(4)) | {32, 61, 62, 63}],
        "weights_file": weights_path.name,
        "weights_sha256": sha256(weights_path),
        "checkpoint_sha256": sha256(checkpoint),
        "scaler_sha256": sha256(scaler_path),
        "config_sha256": sha256(config_path),
        "source_checkpoint": checkpoint.as_posix(),
        "source_scaler": scaler_path.as_posix(),
        "source_dataset": portable_dataset_path(config["data"]["source"]),
        "model": model,
        "preprocessing": prep,
        "threshold": config["training"]["classification_threshold"],
        "label_rule": config["data"]["label_rule"],
    }
    if "sources" in config["data"]:
        manifest["source_datasets"] = [
            portable_dataset_path(source) for source in config["data"]["sources"]
        ]
        manifest["train_rooms"] = config["split"]["train_rooms"]
        manifest["held_out_test_room"] = config["split"]["held_out_test_room"]
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 12345])
    parser.add_argument("--output", type=Path, default=Path("live_continuous/artifacts/cutoff10"))
    args = parser.parse_args()
    for seed in args.seeds:
        print(f"Exported {export(args.experiment, seed, args.output)}")


if __name__ == "__main__":
    main()
