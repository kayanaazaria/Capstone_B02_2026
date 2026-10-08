#!/usr/bin/env python3
"""Visual before/after inspection for the optional causal Hampel stage."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from .hampel import causal_hampel, read_fall_annotations, summarize_hampel
    from .preprocess_pipeline_v1 import (
        SC_COLS,
        butterworth_lpf,
        interpolate_trial,
        load_trial,
        remove_dc,
    )
except ImportError:
    from hampel import causal_hampel, read_fall_annotations, summarize_hampel
    from preprocess_pipeline_v1 import (
        SC_COLS,
        butterworth_lpf,
        interpolate_trial,
        load_trial,
        remove_dc,
    )


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = ROOT / "dataset_opi"
DEFAULT_ANNOTATIONS = ROOT / "preprocessing/annotations/fall_intervals.csv"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument(
        "--source-csv",
        help="annotation source path when --file is outside --data-root",
    )
    parser.add_argument(
        "--subcarrier",
        type=int,
        help="channel index 0-55; defaults to the most replaced channel",
    )
    parser.add_argument("--hampel-window", type=int, default=7)
    parser.add_argument("--hampel-n-sigma", type=float, default=3.5)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report-out", type=Path)
    return parser.parse_args()


def source_name(path: Path, data_root: Path, explicit: str | None) -> str:
    if explicit:
        return explicit.replace("\\", "/")
    try:
        return path.resolve().relative_to(data_root.resolve()).as_posix()
    except ValueError:
        return path.name


def add_event_span(axis, event_interval):
    if event_interval is not None:
        axis.axvspan(
            event_interval[0],
            event_interval[1],
            color="tab:red",
            alpha=0.12,
            label="manual fall interval",
        )


def main():
    args = parse_args()
    if args.subcarrier is not None and not 0 <= args.subcarrier < len(SC_COLS):
        raise ValueError(f"--subcarrier must be between 0 and {len(SC_COLS)-1}")

    source = source_name(args.file, args.data_root, args.source_csv)
    annotations = read_fall_annotations(args.annotations)
    event_interval = annotations.get(source)

    frame = load_trial(args.file)
    signal, fs, _ = interpolate_trial(frame, verbose=True)
    if signal is None:
        raise ValueError("Interpolation failed")
    dc_removed = remove_dc(signal, fs)
    hampel_signal, replaced = causal_hampel(
        dc_removed,
        window_samples=args.hampel_window,
        n_sigma=args.hampel_n_sigma,
    )
    butter_off = butterworth_lpf(dc_removed, fs)
    butter_on = butterworth_lpf(hampel_signal, fs)
    report = summarize_hampel(
        dc_removed,
        hampel_signal,
        replaced,
        fs,
        event_interval=event_interval,
    )
    report.update(
        {
            "source_csv": source,
            "hampel_window_samples": args.hampel_window,
            "hampel_n_sigma": args.hampel_n_sigma,
            "lookahead_samples": 0,
        }
    )

    per_channel = replaced.sum(axis=0)
    channel = (
        int(np.argmax(per_channel))
        if args.subcarrier is None
        else args.subcarrier
    )
    time_seconds = np.arange(len(signal), dtype=np.float64) / fs
    changed = replaced[:, channel]
    aggregate_dc = np.sqrt(np.mean(np.square(dc_removed), axis=1))
    aggregate_hampel = np.sqrt(np.mean(np.square(hampel_signal), axis=1))
    aggregate_off = np.sqrt(np.mean(np.square(butter_off), axis=1))
    aggregate_on = np.sqrt(np.mean(np.square(butter_on), axis=1))

    figure, axes = plt.subplots(4, 1, figsize=(13, 13), sharex=True)
    axes[0].plot(
        time_seconds,
        dc_removed[:, channel],
        label="after EMA, before Hampel",
        alpha=0.65,
    )
    axes[0].plot(
        time_seconds,
        hampel_signal[:, channel],
        label="after causal Hampel",
        linewidth=1.2,
    )
    axes[0].scatter(
        time_seconds[changed],
        dc_removed[changed, channel],
        color="tab:red",
        s=18,
        label="replaced original sample",
        zorder=3,
    )
    axes[0].set_title(
        f"Channel {channel}: Hampel replacements "
        f"({int(per_channel[channel])} samples)"
    )
    axes[0].set_ylabel("Amplitude")
    add_event_span(axes[0], event_interval)
    axes[0].legend(loc="upper right")

    axes[1].plot(
        time_seconds,
        butter_off[:, channel],
        label="Butterworth without Hampel",
        alpha=0.75,
    )
    axes[1].plot(
        time_seconds,
        butter_on[:, channel],
        label="Butterworth after Hampel",
        linewidth=1.2,
    )
    axes[1].set_title("Final filtered signal: off versus on")
    axes[1].set_ylabel("Amplitude")
    add_event_span(axes[1], event_interval)
    axes[1].legend(loc="upper right")

    axes[2].plot(
        time_seconds,
        aggregate_dc,
        label="all-channel RMS before Hampel",
        alpha=0.55,
    )
    axes[2].plot(
        time_seconds,
        aggregate_hampel,
        label="all-channel RMS after Hampel",
        linewidth=1.1,
    )
    axes[2].plot(
        time_seconds,
        aggregate_off,
        label="RMS after Butterworth, Hampel off",
        alpha=0.75,
    )
    axes[2].plot(
        time_seconds,
        aggregate_on,
        label="RMS after Butterworth, Hampel on",
        linewidth=1.2,
    )
    axes[2].set_title("Aggregate motion magnitude across 56 channels")
    axes[2].set_ylabel("RMS amplitude")
    add_event_span(axes[2], event_interval)
    axes[2].legend(loc="upper right")

    replaced_per_time = replaced.sum(axis=1)
    axes[3].bar(
        time_seconds,
        replaced_per_time,
        width=max(0.7 / fs, 0.001),
        color="tab:orange",
    )
    axes[3].set_title(
        "Number of channels replaced at each time "
        f"(longest affected run: {report['longest_affected_timepoint_run']})"
    )
    axes[3].set_ylabel("Channels")
    axes[3].set_xlabel("Time (s)")
    add_event_span(axes[3], event_interval)

    for axis in axes:
        axis.grid(alpha=0.25)
    figure.suptitle(
        f"Causal Hampel inspection: {source}\n"
        f"history={args.hampel_window} samples, "
        f"threshold={args.hampel_n_sigma} MAD, look-ahead=0",
        fontsize=13,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.96))

    out_path = args.out or args.file.with_suffix(".hampel.png")
    report_path = args.report_out or out_path.with_suffix(".json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(figure)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"Hampel replaced {report['replaced_cells']} cells "
        f"({report['replacement_pct']:.4f}%), affecting "
        f"{report['affected_timepoints']} timepoints; "
        f"longest run={report['longest_affected_timepoint_run']}"
    )
    if report["event"] is not None:
        event = report["event"]
        print(
            "Fall interval: "
            f"{event['replacement_pct']:.4f}% cells replaced, "
            f"energy retained={event['energy_retained_pct']:.2f}%, "
            f"contrast retained={event['contrast_retained_pct']:.2f}%"
        )
    else:
        print(f"No fall annotation matched source_csv={source}")
    print(f"Saved plot: {out_path}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
