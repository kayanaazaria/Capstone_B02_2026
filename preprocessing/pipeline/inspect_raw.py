#!/usr/bin/env python3
"""Plot every active subcarrier in a raw amplitude CSV, before preprocessing.

Examples:
    python preprocessing/pipeline/inspect_raw.py --file datasets\\walk\\csi_walk_001.csv
    python preprocessing/pipeline/inspect_raw.py --file capture.csv --plot heatmap --out raw.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SUBCARRIER_COLUMNS = [f"sc_{index:03d}" for index in range(56)]


def load_raw_trial(path: Path):
    """Load timestamps and all 56 raw amplitude columns without preprocessing."""
    frame = pd.read_csv(path)
    required = {"timestamp_us", *SUBCARRIER_COLUMNS}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path}: missing required CSV columns: {', '.join(missing)}")
    if len(frame) < 2:
        raise ValueError(f"{path}: at least two samples are required")

    timestamps = pd.to_numeric(frame["timestamp_us"], errors="coerce").to_numpy(
        dtype=np.float64
    )
    amplitudes = frame[SUBCARRIER_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    ).to_numpy(dtype=np.float64)
    if not np.isfinite(timestamps).all():
        raise ValueError(f"{path}: timestamp_us contains missing or non-numeric values")
    if not np.isfinite(amplitudes).all():
        raise ValueError(f"{path}: subcarrier columns contain missing or non-numeric values")

    times = (timestamps - timestamps[0]) / 1e6
    return times, amplitudes


def plot_raw_trial(times, amplitudes, plot_type: str, title: str):
    """Create point, heatmap, or combined views of the unprocessed samples."""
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
            ax.set_title("Raw samples — all 56 subcarriers (points)")
            ax.set_ylabel("Amplitude")
            ax.grid(alpha=0.2)
        else:
            image = ax.imshow(
                amplitudes.T,
                aspect="auto",
                interpolation="nearest",
                origin="lower",
                extent=(times[0], times[-1], -0.5, 55.5),
                cmap="viridis",
            )
            colorbar = fig.colorbar(image, ax=ax)
            colorbar.set_label("Amplitude")
            ax.set_title("Raw amplitudes — all 56 subcarriers (heatmap)")
            ax.set_ylabel("Subcarrier index")
            ax.set_yticks(np.arange(0, 56, 5))

    axes[-1, 0].set_xlabel("Time from first CSV timestamp (s)")
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="Raw amplitude trial CSV")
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
        help="output PNG (default: alongside input as *.inspect_raw.png)",
    )
    args = parser.parse_args()

    times, amplitudes = load_raw_trial(args.file)
    fig = plot_raw_trial(times, amplitudes, args.plot, args.file.name)
    output = args.out or args.file.with_suffix(".inspect_raw.png")
    fig.savefig(output, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"Inspecting: {args.file}")
    print(f"  raw samples: {len(times)}; active subcarriers: {amplitudes.shape[1]}")
    print(f"  duration: {times[-1] - times[0]:.3f}s")
    print(f"  plots: {args.plot}")
    print(f"[SAVED] {output}")


if __name__ == "__main__":
    main()
