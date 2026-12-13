#!/usr/bin/env python3
"""Plot all 56 channels after the fixed all_rooms_revised preprocessing.

Examples:
    python preprocessing/pipeline/inspect_after_preprocess.py --file datasets\\walk\\csi_walk_001.csv
    python preprocessing/pipeline/inspect_after_preprocess.py --file capture.csv --plot heatmap --out processed.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .inspect_trial import (
        DEFAULT_ARTIFACT,
        load_artifact,
        load_source,
        resample_to_grid,
    )
    from .preprocess_pipeline_v1 import butterworth_lpf, remove_dc
except ImportError:
    from inspect_trial import (
        DEFAULT_ARTIFACT,
        load_artifact,
        load_source,
        resample_to_grid,
    )
    from preprocess_pipeline_v1 import butterworth_lpf, remove_dc


def plot_preprocessed_trial(times, amplitudes, plot_type: str, title: str):
    """Create point, heatmap, or combined views of the processed samples."""
    panels = ("points", "heatmap") if plot_type == "both" else (plot_type,)
    fig, axes = plt.subplots(
        len(panels),
        1,
        figsize=(14, 6 if len(panels) == 1 else 10),
        sharex=len(panels) == 2,
        squeeze=False,
    )

    for ax, panel in zip(axes[:, 0], panels):
        if panel == "points":
            subcarrier_indices = np.tile(np.arange(56), len(times))
            points = ax.scatter(
                np.repeat(times, 56),
                amplitudes.reshape(-1),
                c=subcarrier_indices,
                cmap="turbo",
                vmin=-0.5,
                vmax=55.5,
                s=8,
                alpha=0.55,
                rasterized=True,
            )
            colorbar = fig.colorbar(points, ax=ax, ticks=np.arange(0, 56, 5))
            colorbar.set_label("Subcarrier index")
            ax.set_title("Preprocessed samples — all 56 subcarriers (points)")
            ax.set_ylabel("Standard score")
            ax.grid(alpha=0.2)
        else:
            image = ax.imshow(
                amplitudes.T,
                aspect="auto",
                interpolation="nearest",
                origin="lower",
                extent=(times[0], times[-1], -0.5, 55.5),
                cmap="coolwarm",
            )
            colorbar = fig.colorbar(image, ax=ax)
            colorbar.set_label("Standard score")
            ax.set_title("Preprocessed values — all 56 subcarriers (heatmap)")
            ax.set_ylabel("Subcarrier index")
            ax.set_yticks(np.arange(0, 56, 5))

    axes[-1, 0].set_xlabel("Time from first CSV timestamp (s)")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="Trial CSV or CSI_DATA text capture")
    parser.add_argument(
        "--plot",
        choices=("both", "points", "heatmap"),
        default="both",
        help="plot both views or only one (default: both)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output PNG (default: alongside input as *.inspect_after_preprocess.png)",
    )
    parser.add_argument(
        "--artifact",
        type=Path,
        default=DEFAULT_ARTIFACT,
        help=f"all_rooms_revised seed-42 artifact directory (default: {DEFAULT_ARTIFACT})",
    )
    args = parser.parse_args()

    manifest, channel_order, scaler_mean, scaler_scale = load_artifact(args.artifact)
    frame, source_type = load_source(args.file, channel_order)
    if len(frame) < 2:
        raise ValueError(f"{args.file}: at least two valid samples are required")

    prep = manifest["preprocessing"]
    fs = float(prep["target_fs_hz"])
    times, resampled, unique_real_samples = resample_to_grid(frame, fs)
    if len(resampled) < 2:
        raise ValueError(f"{args.file}: preprocessing produced fewer than two samples")

    dc_removed = remove_dc(resampled, fs, tau_sec=float(prep["dc_ema_tau_sec"]))
    filtered = butterworth_lpf(
        dc_removed,
        fs,
        cutoff=float(prep["butterworth_cutoff_hz"]),
        order=int(prep["butterworth_order"]),
    )
    normalized = (filtered - scaler_mean) / scaler_scale

    fig = plot_preprocessed_trial(times, normalized, args.plot, args.file.name)
    output = args.out or args.file.with_suffix(".inspect_after_preprocess.png")
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)

    duration = len(resampled) / fs
    real_rate = unique_real_samples / duration if duration > 0 else 0.0
    print(f"Inspecting: {args.file}")
    print(f"  input: {source_type}; {len(frame)} valid samples")
    print(f"  resampling: {len(resampled)} samples at {fs:.0f} Hz")
    print(f"  real sample rate: {real_rate:.1f} Hz")
    print(
        f"  preprocessing: EMA DC removal (tau={prep['dc_ema_tau_sec']}s), "
        f"Butterworth order {prep['butterworth_order']} "
        f"(cutoff {prep['butterworth_cutoff_hz']} Hz), "
        f"StandardScaler (seed {manifest['seed']})"
    )
    print(f"  channels: {normalized.shape[1]}; plots: {args.plot}")
    print(f"[SAVED] {output}")


if __name__ == "__main__":
    main()
