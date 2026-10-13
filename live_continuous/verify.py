"""Host-only checks of exported inference and causal preprocessing parity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.signal import butter, sosfilt

from .model import NumpyFallModel
from .packets import Packet, read_csv, unwrap_timestamps
from .stream import StreamPreprocessor, butter4_sos


def verify_model(experiment: Path, artifact_root: Path) -> None:
    sys.path.insert(0, str(Path("ml_model").resolve()))
    from model import CNN1D_GRU_FallDetector

    split = np.load(experiment / "v1_split.npz")
    scaler = joblib.load(experiment / "v1_scaler.joblib")
    # v1_split.npz already contains scaled windows. The deployment model
    # accepts unscaled windows and applies the saved scaler exactly once.
    scaled_windows = np.concatenate([split["X_val"][:3], split["X_test"][:3]])
    raw_windows = scaler.inverse_transform(
        scaled_windows.reshape(-1, 56)
    ).reshape(scaled_windows.shape)
    for seed in (2026, 12345):
        deploy = NumpyFallModel(artifact_root / f"seed_{seed}")
        torch_model = CNN1D_GRU_FallDetector(deploy.manifest["model"])
        state = torch.load(experiment / f"seed_{seed}" / "best_model.pt",
                           map_location="cpu", weights_only=True)
        torch_model.load_state_dict(state)
        torch_model.eval()
        with torch.no_grad():
            reference = torch_model(torch.tensor(scaled_windows, dtype=torch.float32)).numpy()
        actual = np.array([deploy.logit(w) for w in raw_windows])
        error = float(np.max(np.abs(reference - actual)))
        print(f"seed {seed}: max logit error={error:.8f}")
        if error > 2e-4:
            raise AssertionError("NumPy inference differs from PyTorch")


def verify_preprocessing(trial: Path) -> None:
    from preprocessing.pipeline.preprocess_pipeline_v1 import (
        load_trial, interpolate_trial, remove_dc, butterworth_lpf, make_windows)

    df = load_trial(trial)
    signal, fs, _ = interpolate_trial(df)
    expected = make_windows(butterworth_lpf(remove_dc(signal, fs), fs), fs)[0]
    actual = []
    stream = StreamPreprocessor(fs_hz=fs, min_rate_hz=0)
    for packet in read_csv(trial):
        actual.extend(w.values for w in stream.push(packet))
    if len(actual) != len(expected):
        raise AssertionError(f"Window count differs: {len(actual)} vs {len(expected)}")
    error = float(np.max(np.abs(np.array(actual) - np.array(expected))))
    print(f"{trial}: windows={len(actual)}; max preprocessing error={error:.8f}")
    if error > 1e-5:
        raise AssertionError("Streaming preprocessing differs from training preprocessing")
    impulse = np.zeros(300)
    impulse[0] = 1
    sos_error = float(np.max(np.abs(sosfilt(butter4_sos(fs), impulse) -
                                    sosfilt(butter(4, 10, fs=fs, output="sos"), impulse))))
    print(f"Butterworth impulse-response error={sos_error:.8f}")
    if sos_error > 1e-10:
        raise AssertionError("Butterworth response mismatch")


def verify_timing_guards() -> None:
    amplitude = np.ones(56)
    wrapped = list(unwrap_timestamps(iter([
        Packet(2**32 - 10_000, 1, -60, amplitude),
        Packet(5_000, 2, -60, amplitude),
    ])))
    if wrapped[1].timestamp_us - wrapped[0].timestamp_us != 15_000:
        raise AssertionError("ESP timestamp wrap was not unwrapped")
    stream = StreamPreprocessor(fs_hz=100)
    for index in range(200):
        stream.push(Packet(index * 10_000, index, -60, amplitude))
    previous_count = stream.grid_count
    stream.push(Packet(1_990_000, 199, -60, amplitude))
    if stream.rejected_packets != 1 or stream.grid_count != previous_count:
        raise AssertionError("Duplicate timestamp created a sample")
    stream.push(Packet(4_000_000, 200, -60, amplitude))
    if stream.grid_count != 0 or stream.origin_us != 4_000_000:
        raise AssertionError("Long gap did not reset preprocessing")
    print("Timestamp wrap, duplicate, and long-gap guards passed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=Path("live_continuous/artifacts/cutoff10"))
    parser.add_argument("--trial", type=Path, required=True)
    args = parser.parse_args()
    verify_model(args.experiment, args.artifacts)
    verify_preprocessing(args.trial)
    verify_timing_guards()
    print("Export and preprocessing verification passed.")


if __name__ == "__main__":
    main()
