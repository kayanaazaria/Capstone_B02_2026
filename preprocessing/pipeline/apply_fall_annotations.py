#!/usr/bin/env python3
"""Apply manual fall intervals to an existing windowed CSI dataset.

The original activity label is preserved in ``y``. A new ``y_binary`` array is
created for model training. Non-fall recordings always receive 0. For a fall
recording, labels are assigned from its overlap with the manual interval:

    overlap >= --min-fall-overlap-sec  ->  1 (fall)
    overlap == 0                       ->  0 (non-fall)
    partial overlap below the minimum  -> -1 (ambiguous; excluded in training)
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT
    / "preprocessing/processed/now_opi_2win_025_200"
    / "shared_filtered/filtered_windows.npz"
)
DEFAULT_ANNOTATIONS = ROOT / "preprocessing/annotations/fall_intervals.csv"
DEFAULT_DATA_ROOT = ROOT / "dataset_opi"
DEFAULT_OUTPUT = (
    ROOT
    / "preprocessing/processed/now_opi_2win_025_200"
    / "manual_labels/filtered_windows.npz"
)


def read_annotations(path: Path) -> dict[str, tuple[float, float]]:
    annotations = {}
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            source = row["source_csv"].replace("\\", "/")
            if not row["fall_start_sec"] or not row["fall_end_sec"]:
                raise ValueError(f"Missing fall interval for {source}")
            start = float(row["fall_start_sec"])
            end = float(row["fall_end_sec"])
            if not 0 <= start < end:
                raise ValueError(f"Invalid fall interval for {source}: {start}, {end}")
            if source in annotations:
                raise ValueError(f"Duplicate annotation for {source}")
            annotations[source] = (start, end)
    return annotations


def trial_sources(data_root: Path) -> dict[int, str]:
    """Reproduce the trial ID ordering used by preprocess_pipeline_v1.py."""
    result = {}
    trial_id = 0
    for activity_dir in sorted(path for path in data_root.iterdir() if path.is_dir()):
        for csv_path in sorted(activity_dir.glob("*.csv")):
            result[trial_id] = csv_path.relative_to(data_root).as_posix()
            trial_id += 1
    return result


def sample_rate(path: Path) -> float:
    timestamps = pd.to_numeric(
        pd.read_csv(path, usecols=["timestamp_us"])["timestamp_us"],
        errors="coerce",
    ).dropna().sort_values().drop_duplicates().to_numpy()
    if len(timestamps) < 2:
        raise ValueError(f"Too few timestamps in {path}")
    median_dt_sec = float(np.median(np.diff(timestamps))) / 1e6
    if median_dt_sec <= 0:
        raise ValueError(f"Invalid timestamp spacing in {path}")
    return 1.0 / median_dt_sec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--window-sec", type=float, default=2.0)
    parser.add_argument("--stride-sec", type=float, default=0.25)
    parser.add_argument(
        "--min-fall-overlap-sec",
        type=float,
        default=0.5,
        help=(
            "minimum overlap with the annotated fall interval for a positive "
            "label; smaller non-zero overlaps are marked -1 (default: 0.5)"
        ),
    )
    args = parser.parse_args()

    if not 0 < args.min_fall_overlap_sec <= args.window_sec:
        raise ValueError(
            "--min-fall-overlap-sec must be greater than 0 and no larger "
            "than --window-sec"
        )

    annotations = read_annotations(args.annotations)
    id_to_source = trial_sources(args.data_root)
    source_to_id = {source: trial_id for trial_id, source in id_to_source.items()}

    missing_sources = sorted(set(annotations) - set(source_to_id))
    if missing_sources:
        raise ValueError(f"Annotations refer to unknown files: {missing_sources}")

    with np.load(args.input, allow_pickle=True) as data:
        required = {"X", "y", "trial_id"}
        if not required.issubset(data.files):
            raise ValueError(f"Input must contain {sorted(required)}; found {data.files}")
        X = data["X"]
        activities = data["y"].astype(str)
        trial_ids = data["trial_id"].astype(np.int64)

    n = len(X)
    if len(activities) != n or len(trial_ids) != n:
        raise ValueError("X, y, and trial_id lengths do not match")

    binary = np.zeros(n, dtype=np.int64)
    sources = np.empty(n, dtype=object)
    starts = np.empty(n, dtype=np.float64)
    ends = np.empty(n, dtype=np.float64)
    overlaps = np.zeros(n, dtype=np.float64)

    for trial_id in np.unique(trial_ids):
        trial_id = int(trial_id)
        if trial_id not in id_to_source:
            raise ValueError(f"No raw CSV mapping for trial_id={trial_id}")
        source = id_to_source[trial_id]
        indices = np.flatnonzero(trial_ids == trial_id)
        activity = source.split("/", 1)[0]
        if np.any(activities[indices] != activity):
            raise ValueError(f"Activity mismatch for trial_id={trial_id} ({source})")

        fs = sample_rate(args.data_root / source)
        stride_samples = int(args.stride_sec * fs)
        window_samples = int(args.window_sec * fs)
        for position, index in enumerate(indices):
            window_start = position * stride_samples / fs
            window_end = (position * stride_samples + window_samples) / fs
            sources[index] = source
            starts[index] = window_start
            ends[index] = window_end

        if activity.startswith("fall_"):
            if source not in annotations:
                raise ValueError(f"No manual annotation for fall trial {source}")
            event_start, event_end = annotations[source]
            overlaps[indices] = np.maximum(
                0.0,
                np.minimum(ends[indices], event_end)
                - np.maximum(starts[indices], event_start),
            )
            trial_overlaps = overlaps[indices]
            binary[indices] = np.where(
                trial_overlaps >= args.min_fall_overlap_sec,
                1,
                np.where(trial_overlaps <= 1e-9, 0, -1),
            )

    used_fall_sources = set(sources[np.char.startswith(activities, "fall_")])
    unused_annotations = sorted(set(annotations) - used_fall_sources)
    if unused_annotations:
        raise ValueError(f"Annotated fall trials absent from window data: {unused_annotations}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X=X,
        y=activities,
        y_binary=binary,
        trial_id=trial_ids,
        source_csv=sources.astype(str),
        window_start_sec=starts,
        window_end_sec=ends,
        event_overlap_sec=overlaps,
        label_rule=np.array(
            f"fall overlap >= {args.min_fall_overlap_sec:.3f}s; "
            "zero overlap -> non-fall; partial boundary overlap -> excluded"
        ),
        min_fall_overlap_sec=np.array(args.min_fall_overlap_sec),
    )

    fall_source_mask = np.char.startswith(activities, "fall_")
    print(f"Saved: {args.output}")
    print(f"Windows: {n}")
    print(f"Positive fall windows: {int(np.sum(binary == 1))}")
    print(f"Negative windows: {int((binary == 0).sum())}")
    print(f"Ambiguous boundary windows excluded: {int((binary == -1).sum())}")
    print(
        "Zero-overlap windows from fall recordings labeled non-fall: "
        f"{int(np.sum(fall_source_mask & (binary == 0)))}"
    )


if __name__ == "__main__":
    main()
