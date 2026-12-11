#!/usr/bin/env python3
"""Visualize one trial through the fixed all_rooms_revised seed-42 pipeline.

Examples:
    python preprocessing/pipeline/inspect_trial.py --file datasets\\walk\\csi_walk_001.csv
    python -m preprocessing.pipeline.inspect_trial --file capture.log --out inspect.png

The input can be a selected-amplitude trial CSV (sc_000..sc_055) or a text
capture containing NanoESP CSI_DATA I/Q records. CSVs no longer retain I/Q.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from .preprocess_pipeline_v1 import (
        SC_COLS,
        butterworth_lpf,
        load_trial,
        make_windows,
        remove_dc,
    )
except ImportError:
    from preprocess_pipeline_v1 import (
        SC_COLS,
        butterworth_lpf,
        load_trial,
        make_windows,
        remove_dc,
    )


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ARTIFACT = (
    REPO_ROOT
    / "live_continuous"
    / "artifacts"
    / "all_rooms_revised"
    / "seed_42"
)
EXPECTED_PIPELINE = {
    "target_fs_hz": 100,
    "dc_ema_tau_sec": 3.0,
    "butterworth_order": 4,
    "butterworth_cutoff_hz": 10.0,
    "window_sec": 1.5,
    "stride_sec": 0.25,
    "target_samples": 150,
}


def load_artifact(artifact_dir):
    """Load and validate the model artifact's channel order and scaler."""
    manifest_path = artifact_dir / "manifest.json"
    weights_path = artifact_dir / "weights.npz"
    if not manifest_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(
            f"Expected manifest.json and weights.npz in {artifact_dir}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("seed") != 42:
        raise ValueError(f"{manifest_path}: expected seed 42")
    prep = manifest.get("preprocessing", {})
    for key, expected in EXPECTED_PIPELINE.items():
        if prep.get(key) != expected:
            raise ValueError(
                f"{manifest_path}: {key}={prep.get(key)!r}; expected {expected!r}"
            )

    digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
    if digest != manifest.get("weights_sha256"):
        raise ValueError(f"Weight checksum mismatch: {weights_path}")

    channel_order = np.asarray(manifest.get("channel_order"), dtype=int)
    if channel_order.shape != (56,):
        raise ValueError(f"{manifest_path}: expected 56 selected channels")

    with np.load(weights_path, allow_pickle=False) as weights:
        mean = weights["scaler_mean"].astype(np.float64)
        scale = weights["scaler_scale"].astype(np.float64)
    if mean.shape != (56,) or scale.shape != (56,):
        raise ValueError(f"{weights_path}: expected 56-channel scaler arrays")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError(f"{weights_path}: scaler contains invalid values")
    return manifest, channel_order, mean, scale


def _read_iq_capture(path, channel_order):
    """Parse CSI_DATA records and calculate the selected amplitudes."""
    rows = []
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if "CSI_DATA" not in line or "[" not in line or "]" not in line:
                continue
            try:
                left, right = line.index("["), line.rindex("]")
                fields = line[:left].rstrip(',"').split(",")
                raw_iq = np.fromstring(line[left + 1:right], sep=",", dtype=np.float64)
                if len(fields) < 10 or raw_iq.size != 128 or not np.isfinite(raw_iq).all():
                    continue
                amplitudes = np.hypot(raw_iq[::2], raw_iq[1::2])[channel_order]
                rows.append({
                    "timestamp_us": int(fields[9]),
                    "seq": int(fields[1]) if fields[1] else np.nan,
                    "rssi": float(fields[3]) if fields[3] else np.nan,
                    **{col: value for col, value in zip(SC_COLS, amplitudes)},
                })
            except (ValueError, IndexError):
                continue

    if not rows:
        raise ValueError(f"{path}: no valid CSI_DATA I/Q records found")
    frame = pd.DataFrame(rows).sort_values("timestamp_us", kind="stable")
    frame = frame.drop_duplicates("timestamp_us", keep="first").reset_index(drop=True)
    return frame


def load_source(path, channel_order):
    """Load either a selected-amplitude CSV or raw CSI_DATA I/Q capture."""
    with path.open("r", newline="", encoding="utf-8-sig", errors="replace") as handle:
        header = next(csv.reader(handle), [])
    if set(SC_COLS).issubset(header):
        return load_trial(path), "selected-amplitude CSV"
    return _read_iq_capture(path, channel_order), "raw CSI_DATA I/Q capture"


def resample_to_grid(frame, fs_hz):
    """Linearly interpolate measured amplitudes onto the fixed-rate grid."""
    timestamps = frame["timestamp_us"].to_numpy(dtype=np.float64)
    timestamps = (timestamps - timestamps[0]) / 1e6
    timestamps, unique_indices = np.unique(timestamps, return_index=True)
    amplitudes = frame[SC_COLS].to_numpy(dtype=np.float64)[unique_indices]
    if len(timestamps) < 2 or timestamps[-1] <= 0:
        raise ValueError("At least two distinct timestamps are required")

    times = np.arange(0.0, timestamps[-1], 1.0 / fs_hz)
    signal = np.column_stack([
        np.interp(times, timestamps, amplitudes[:, channel])
        for channel in range(len(SC_COLS))
    ])
    return times, signal, len(timestamps)


def _window_spans(ax, windows):
    for index, window in enumerate(windows):
        start, end = window
        ax.axvspan(start, end, color="tab:blue", alpha=0.10, zorder=0)
        ax.text(
            (start + end) / 2,
            0.86,
            f"W{index}",
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=7,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Inspect a trial through fixed 100 Hz all_rooms_revised preprocessing."
    )
    parser.add_argument("--file", required=True, type=Path, help="trial CSV or CSI_DATA text capture")
    parser.add_argument(
        "--subcarrier",
        type=int,
        default=20,
        help="selected channel index (0-55; default: 20)",
    )
    parser.add_argument("--out", type=Path, default=None, help="output PNG (default: alongside input)")
    parser.add_argument(
        "--artifact",
        type=Path,
        default=DEFAULT_ARTIFACT,
        help=f"all_rooms_revised seed-42 artifact directory (default: {DEFAULT_ARTIFACT})",
    )
    args = parser.parse_args()

    if not 0 <= args.subcarrier < 56:
        parser.error("--subcarrier must be between 0 and 55")

    manifest, channel_order, scaler_mean, scaler_scale = load_artifact(args.artifact)
    frame, source_type = load_source(args.file, channel_order)
    if len(frame) < 2:
        raise ValueError(f"{args.file}: at least two valid samples are required")

    selected_col = SC_COLS[args.subcarrier]
    physical_channel = int(channel_order[args.subcarrier])
    t_real = (
        frame["timestamp_us"].to_numpy(dtype=np.float64)
        - float(frame["timestamp_us"].iloc[0])
    ) / 1e6
    raw_selected = frame[selected_col].to_numpy(dtype=np.float64)
    fs = float(manifest["preprocessing"]["target_fs_hz"])

    times, resampled, unique_real_samples = resample_to_grid(frame, fs)
    duration = len(resampled) / fs
    real_rate = unique_real_samples / duration if duration > 0 else 0.0
    gate = manifest["preprocessing"]["quality_gate"]
    duration_ok = duration <= float(gate["max_duration_sec"])
    rate_ok = real_rate >= float(gate["min_real_samples_per_sec"])

    dc_removed = remove_dc(resampled, fs)
    filtered = butterworth_lpf(
        dc_removed,
        fs,
        cutoff=EXPECTED_PIPELINE["butterworth_cutoff_hz"],
        order=EXPECTED_PIPELINE["butterworth_order"],
    )
    windows, kept, dropped = make_windows(filtered, fs)
    window_info = [
        (
            index * EXPECTED_PIPELINE["stride_sec"],
            index * EXPECTED_PIPELINE["stride_sec"]
            + EXPECTED_PIPELINE["window_sec"],
        )
        for index in range(len(windows))
    ]
    normalized = (filtered - scaler_mean) / scaler_scale
    normalized_windows = [
        (window - scaler_mean) / scaler_scale for window in windows
    ]

    print(f"Inspecting: {args.file}")
    print(f"  input: {source_type}; {len(frame)} valid samples")
    print(
        f"  acquisition: "
        + ("raw I/Q used to calculate amplitude" if source_type == "raw CSI_DATA I/Q capture"
           else "I/Q not present in this amplitude-only CSV")
    )
    print(f"  amplitude/channel selection: 64 -> 56; plotting {selected_col}")
    print(f"  resampling: {len(resampled)} samples at {fs:.0f} Hz")
    print(
        f"  quality gate: duration {duration:.2f}s "
        f"({'PASS' if duration_ok else 'FAIL'}); real rate {real_rate:.1f} Hz "
        f"({'PASS' if rate_ok else 'FAIL'})"
    )
    print("  DC removal: causal EMA, tau=3.0s")
    print("  low-pass: causal Butterworth order 4, cutoff 10 Hz")
    print(
        f"  windowing: {len(windows)} windows, 1.50s / 0.25s stride, "
        f"shape {tuple(windows[0].shape) if windows else '(0, 150, 56)'}"
    )
    print(
        f"  normalization: StandardScaler from all_rooms_revised seed "
        f"{manifest['seed']} (mean/scale applied per selected channel)"
    )
    if normalized_windows:
        shapes = sorted({window.shape for window in normalized_windows})
        print(f"  normalized window shape(s): {shapes}")
    if dropped:
        print(f"  [WARN] pipeline reported {dropped} dropped complete windows")
    else:
        print(f"  [OK] {kept} complete windows retained")

    fig, axes = plt.subplots(7, 1, figsize=(13, 18), sharex=True)
    axes[0].plot(
        t_real,
        raw_selected,
        "o",
        ms=3,
        alpha=0.7,
        color="tab:orange",
        label="real capture samples",
    )
    axes[0].set_title(f"1. Raw calculated amplitude from I/Q — {selected_col}")
    axes[0].set_ylabel("Amplitude")
    axes[0].legend(loc="upper right")

    amplitude_matrix = frame[SC_COLS].to_numpy(dtype=np.float64).T
    axes[1].imshow(
        amplitude_matrix,
        aspect="auto",
        interpolation="nearest",
        extent=(t_real[0], t_real[-1], 55.5, -0.5),
    )
    axes[1].set_title("3. Selected 56-subcarrier amplitude matrix")
    axes[1].set_ylabel("Selected index")

    axes[2].plot(
        times,
        resampled[:, args.subcarrier],
        color="tab:blue",
        lw=1.0,
        label="uniform-grid signal",
    )
    axes[2].plot(
        t_real,
        raw_selected,
        "o",
        color="tab:orange",
        ms=3,
        alpha=0.65,
        label="original samples",
    )
    axes[2].set_title(f"4. Interpolated onto the fixed {fs:.0f} Hz grid")
    axes[2].set_ylabel("Amplitude")
    axes[2].legend(loc="upper right")

    axes[3].plot(times, dc_removed[:, args.subcarrier], lw=1.0)
    axes[3].axhline(0, lw=0.5, ls="--", color="black")
    axes[3].set_title("5. After causal EMA DC removal (tau=3.0s)")
    axes[3].set_ylabel("Amplitude")

    axes[4].plot(times, filtered[:, args.subcarrier], lw=1.0)
    axes[4].axhline(0, lw=0.5, ls="--", color="black")
    axes[4].set_title("6. After causal Butterworth LPF (order 4, cutoff 10 Hz)")
    axes[4].set_ylabel("Amplitude")

    axes[5].plot(
        times,
        dc_removed[:, args.subcarrier],
        color="tab:blue",
        lw=0.9,
        alpha=0.7,
        label="before LPF",
    )
    axes[5].plot(
        times,
        filtered[:, args.subcarrier],
        color="tab:orange",
        lw=1.0,
        label="after LPF",
    )
    axes[5].set_title("7. Filter comparison")
    axes[5].set_ylabel("Amplitude")
    axes[5].legend(loc="upper right")

    _window_spans(axes[6], window_info)
    before_scale_line, = axes[6].plot(
        times,
        filtered[:, args.subcarrier],
        color="tab:blue",
        lw=0.9,
        label="before normalization (left axis)",
    )
    normalized_axis = axes[6].twinx()
    after_scale_line, = normalized_axis.plot(
        times,
        normalized[:, args.subcarrier],
        color="tab:red",
        lw=1.0,
        label="after StandardScaler (right axis)",
    )
    axes[6].set_title(
        "8. StandardScaler comparison — separate y-axes, all_rooms_revised seed 42"
    )
    axes[6].set_ylabel("Before normalization (amplitude)")
    normalized_axis.set_ylabel("After normalization (standard score)", color="tab:red")
    normalized_axis.tick_params(axis="y", labelcolor="tab:red")
    axes[6].set_xlabel("Time (s)")
    axes[6].legend(
        [before_scale_line, after_scale_line],
        [before_scale_line.get_label(), after_scale_line.get_label()],
        loc="upper right",
    )

    gate_status = "PASS" if duration_ok and rate_ok else "FAIL"
    fig.suptitle(
        f"Fixed preprocessing inspection: {args.file.name}\n"
        f"quality gate: {gate_status} | {fs:.0f} Hz | "
        f"selected {selected_col} (physical channel {physical_channel}) | "
        f"windows: {len(normalized_windows)}",
        fontsize=13,
    )
    for axis in axes:
        axis.grid(alpha=0.25)
    fig.tight_layout(rect=(0, 0, 1, 0.97))

    output = args.out or args.file.with_suffix(".inspect.png")
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVED] {output}")


if __name__ == "__main__":
    main()
