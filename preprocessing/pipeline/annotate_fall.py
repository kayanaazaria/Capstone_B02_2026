#!/usr/bin/env python3
"""Click the active fall interval in one raw trial and save it to the annotation CSV.

Run from the repository root, for example:
    python preprocessing/pipeline/annotate_fall.py --file dataset_opi/fall_forward/csi_fall_forward_001_144042.csv

Use the Matplotlib toolbar to zoom or pan first. Turn the selected toolbar mode
off, then hover over the plot to read the exact time shown by the cursor guide.
Left-click the fall start and end. The times do not need to land on an axis
tick.
"""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from preprocess_pipeline_v1 import (
    butterworth_lpf,
    interpolate_trial,
    load_trial,
    remove_dc,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANNOTATIONS = ROOT / "preprocessing/annotations/fall_intervals.csv"


def load_annotation_row(annotation_path: Path, source_csv: str):
    with annotation_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    if not fields or not {"source_csv", "fall_start_sec", "fall_end_sec"}.issubset(fields):
        raise ValueError("Annotation CSV is missing required columns.")
    matches = [row for row in rows if row["source_csv"] == source_csv]
    if len(matches) != 1:
        raise ValueError(f"Expected one annotation row for {source_csv}; found {len(matches)}.")
    return fields, rows, matches[0]


def show_trial(path: Path, previous):
    df = load_trial(path)
    signal, fs, _ = interpolate_trial(df)
    if signal is None:
        raise ValueError(f"Cannot interpolate {path}.")
    filtered = butterworth_lpf(remove_dc(signal, fs), fs)
    t = np.arange(len(filtered)) / fs

    # Scale each subcarrier only for display, so one large-amplitude channel
    # cannot hide the others in the heatmap. No display values are saved.
    scale = np.maximum(np.std(filtered, axis=0), 1e-6)
    display = np.clip(filtered / scale, -4, 4)
    motion = np.median(np.abs(np.diff(display, axis=0, prepend=display[:1])), axis=1)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    axes[0].imshow(
        display.T,
        aspect="auto",
        origin="lower",
        extent=(0, len(filtered) / fs, 0, filtered.shape[1]),
        cmap="coolwarm",
        vmin=-4,
        vmax=4,
    )
    axes[0].set_ylabel("Subcarrier")
    axes[0].set_title(path.name + " — filtered CSI (display scaled per channel)")
    axes[1].plot(t, motion, lw=1)
    axes[1].set_ylabel("Signal change")
    axes[1].set_xlabel("Seconds from first CSV timestamp")
    axes[1].set_xlim(0, t[-1])
    if previous["fall_start_sec"] and previous["fall_end_sec"]:
        for ax in axes:
            ax.axvspan(
                float(previous["fall_start_sec"]),
                float(previous["fall_end_sec"]),
                color="gold",
                alpha=0.25,
            )

    # Show the current x-coordinate while the user chooses the interval. This
    # makes sub-second selections visible even when the nearest axis tick is
    # much farther away (for example, selecting 0.170 s).
    cursor_lines = [ax.axvline(0, color="lime", lw=1.2, ls="--", visible=False) for ax in axes]
    cursor_text = axes[1].text(
        0.99,
        0.95,
        "Cursor: --",
        transform=axes[1].transAxes,
        ha="right",
        va="top",
        color="white",
        bbox={"facecolor": "black", "alpha": 0.65, "pad": 3},
    )

    def update_cursor(event):
        if event.inaxes not in axes or event.xdata is None:
            return
        for line in cursor_lines:
            line.set_xdata([event.xdata, event.xdata])
            line.set_visible(True)
        cursor_text.set_text(f"Cursor: {event.xdata:.3f} s")
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("motion_notify_event", update_cursor)
    fig.suptitle(
        "Hover to read the exact time, then click fall START and END. "
        "Zoom if needed; close to cancel."
    )
    fig.tight_layout()
    plt.show(block=False)
    clicks = plt.ginput(2, timeout=0, show_clicks=True)
    plt.close(fig)
    if len(clicks) != 2:
        return None
    start, end = sorted(x for x, _ in clicks)
    if not (0 <= start < end <= t[-1]):
        raise ValueError("Clicked interval lies outside the recorded signal.")
    return start, end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True, help="Raw fall trial CSV")
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=ROOT / "dataset_opi",
        help="Root of the trial folders used by source_csv (default: dataset_opi)",
    )
    args = parser.parse_args()

    path = args.file.resolve()
    data_root = args.data_root.resolve()
    try:
        source_csv = path.relative_to(data_root).as_posix()
    except ValueError as exc:
        raise ValueError(f"Trial must be inside {data_root}") from exc
    if not source_csv.startswith("fall_"):
        raise ValueError("This tool is for fall trials only.")

    fields, rows, row = load_annotation_row(args.annotations, source_csv)
    interval = show_trial(path, row)
    if interval is None:
        print("No changes saved.")
        return
    start, end = interval
    print(f"Selected {source_csv}: {start:.3f}s to {end:.3f}s")
    if input("Save this interval? [y/N] ").strip().lower() != "y":
        print("No changes saved.")
        return

    row["fall_start_sec"] = f"{start:.3f}"
    row["fall_end_sec"] = f"{end:.3f}"
    with args.annotations.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved to {args.annotations}")


if __name__ == "__main__":
    main()
