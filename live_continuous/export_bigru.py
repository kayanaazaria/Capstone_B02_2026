"""Export a trained 1D-CNN + BiGRU checkpoint + scaler to a NumPy artifact.

Counterpart to export.py / export_cnn.py. Reads seed_<n>/best_model.pt and the
experiment's v1_scaler.joblib, writes weights.npz + manifest.json with
model_type="cnn_bigru", and parity-checks the NumPy forward pass against
PyTorch on the saved test windows.

Run on the training machine (torch + joblib):
  python -m live_continuous.export_bigru --experiment ml_model/experiments_bigru/<dir> --seeds 2026 12345
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "ml_model") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "ml_model"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def export(experiment: Path, seed: int, output: Path) -> Path:
    seed_dir = experiment / f"seed_{seed}"
    config = json.loads((seed_dir / "config.json").read_text(encoding="utf-8"))
    checkpoint = seed_dir / "best_model.pt"
    scaler_path = experiment / "v1_scaler.joblib"

    model = config["model"]
    prep = config["preprocessing"]
    expected = (model["in_channels"], prep["butterworth_cutoff_hz"],
                prep["window_sec"], prep["stride_sec"], prep["target_samples"])
    if expected != (56, 10.0, 1.5, 0.25, 150):
        raise ValueError(f"Checkpoint configuration is not the baseline: {expected}")
    if config["training"]["random_seed"] != seed:
        raise ValueError("Checkpoint seed does not match its directory")

    scaler = joblib.load(scaler_path)
    if scaler.mean_.shape != (56,) or scaler.scale_.shape != (56,):
        raise ValueError("Expected a fitted 56-channel scaler")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    arrays = {name: value.detach().numpy().astype(np.float32) for name, value in state.items()}
    if not any("reverse" in k for k in arrays):
        raise ValueError("Checkpoint has no reverse GRU weights; not a BiGRU")
    arrays["scaler_mean"] = scaler.mean_.astype(np.float32)
    arrays["scaler_scale"] = scaler.scale_.astype(np.float32)

    target = output / f"seed_{seed}"
    target.mkdir(parents=True, exist_ok=True)
    weights_path = target / "weights.npz"
    np.savez_compressed(weights_path, **arrays)
    manifest = {
        "schema_version": 1,
        "model_type": "cnn_bigru",
        "seed": seed,
        "input_shape": [150, 56],
        "weights_file": weights_path.name,
        "weights_sha256": sha256(weights_path),
        "source_checkpoint": checkpoint.as_posix(),
        "source_dataset": config["data"]["source"],
        "threshold": config["training"]["classification_threshold"],
        "label_rule": config["data"]["label_rule"],
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    from live_continuous.model_bigru import NumpyBiGRUFallModel
    from model_bigru import CNN1D_BiGRU_FallDetector

    split = experiment / "v1_split.npz"
    if split.exists():
        with np.load(split) as d:
            Xte = d["X_test"]
        unscaled = Xte * scaler.scale_.astype(np.float32) + scaler.mean_.astype(np.float32)
        torch_model = CNN1D_BiGRU_FallDetector()
        torch_model.load_state_dict(state)
        torch_model.eval()
        n = min(200, len(unscaled))
        with torch.no_grad():
            t_logit = torch_model(torch.tensor(Xte[:n], dtype=torch.float32)).numpy()
        numpy_model = NumpyBiGRUFallModel(target)
        np_logit = np.array([numpy_model.logit(w) for w in unscaled[:n]])
        diff = float(np.max(np.abs(t_logit - np_logit))) if n else 0.0
        print(f"[PARITY seed {seed}] max |torch - numpy| logit diff on {n} windows: {diff:.2e} "
              f"{'OK' if diff <= 1e-3 else 'WARN'}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 12345])
    parser.add_argument("--output", type=Path, default=Path("live_continuous/artifacts/bigru_allrooms"))
    args = parser.parse_args()
    for seed in args.seeds:
        print(f"Exported {export(args.experiment, seed, args.output)}")


if __name__ == "__main__":
    main()
