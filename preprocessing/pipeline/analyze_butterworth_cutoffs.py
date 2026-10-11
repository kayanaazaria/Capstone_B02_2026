#!/usr/bin/env python3
"""Measure and plot fall-transient preservation across LPF cutoffs.

This script does not create model inputs or train a model. It replays the
shared interpolation and causal EMA stages, applies each requested causal
Butterworth cutoff, and compares annotated fall intervals with the baseline
cutoff. Results are saved as JSON and CSV; ``--plots`` also saves one trace
comparison per annotated fall recording.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

try:
    from .apply_fall_annotations import read_annotations
    from .preprocess_pipeline_v1 import (
        BUTTER_ORDER,
        SC_COLS,
        butterworth_lpf,
        interpolate_trial,
        load_trial,
        remove_dc,
    )
except ImportError:
    from apply_fall_annotations import read_annotations
    from preprocess_pipeline_v1 import (
        BUTTER_ORDER,
        SC_COLS,
        butterworth_lpf,
        interpolate_trial,
        load_trial,
        remove_dc,
    )


ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "dataset_opi")
    parser.add_argument(
        "--annotations",
        type=Path,
        default=ROOT / "preprocessing/annotations/fall_intervals.csv",
    )
    parser.add_argument(
        "--cutoffs",
        type=float,
        nargs="+",
        default=[10.0, 15.0, 20.0],
    )
    parser.add_argument("--baseline-cutoff", type=float, default=20.0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--plots",
        action="store_true",
        help="save a PNG comparison for every annotated fall recording",
    )
    return parser.parse_args()


def energy(values):
    return float(np.sum(np.square(values, dtype=np.float64)))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def safe_ratio(numerator, denominator):
    return float(100.0 * numerator / max(denominator, np.finfo(float).eps))


def correlation(left, right):
    left = np.asarray(left, dtype=np.float64).ravel()
    right = np.asarray(right, dtype=np.float64).ravel()
    if np.std(left) <= np.finfo(float).eps or np.std(right) <= np.finfo(float).eps:
        return None
    return float(np.corrcoef(left, right)[0, 1])


def summarize(rows, cutoffs):
    summaries = {}
    for cutoff in cutoffs:
        selected = [row for row in rows if row["cutoff_hz"] == cutoff]
        summaries[str(cutoff)] = {
            "fall_trials": len(selected),
            "median_event_energy_vs_baseline_pct": float(
                np.median([row["event_energy_vs_baseline_pct"] for row in selected])
            ),
            "minimum_event_energy_vs_baseline_pct": float(
                np.min([row["event_energy_vs_baseline_pct"] for row in selected])
            ),
            "median_event_peak_rms_vs_baseline_pct": float(
                np.median(
                    [row["event_peak_rms_vs_baseline_pct"] for row in selected]
                )
            ),
            "minimum_event_peak_rms_vs_baseline_pct": float(
                np.min([row["event_peak_rms_vs_baseline_pct"] for row in selected])
            ),
            "median_event_correlation_with_baseline": float(
                np.median(
                    [
                        row["event_correlation_with_baseline"]
                        for row in selected
                        if row["event_correlation_with_baseline"] is not None
                    ]
                )
            ),
            "median_event_nrmse_vs_baseline_pct": float(
                np.median([row["event_nrmse_vs_baseline_pct"] for row in selected])
            ),
            "maximum_absolute_peak_time_shift_sec": float(
                np.max(
                    [abs(row["event_peak_time_shift_sec"]) for row in selected]
                )
            ),
        }
    return summaries


def save_plot(path, source, times, interval, signals, baseline_cutoff):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    start, end = interval
    event_mask = (times >= start) & (times < end)
    baseline = signals[baseline_cutoff]
    channel_energy = np.sum(np.square(baseline[event_mask]), axis=0)
    channel = int(np.argmax(channel_energy))

    figure, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for cutoff, signal in sorted(signals.items()):
        aggregate = np.sqrt(np.mean(np.square(signal), axis=1))
        axes[0].plot(times, aggregate, label=f"{cutoff:g} Hz")
        axes[1].plot(times, signal[:, channel], label=f"{cutoff:g} Hz")
    for axis in axes:
        axis.axvspan(start, end, color="tab:red", alpha=0.12)
        axis.grid(alpha=0.25)
        axis.legend(loc="upper right")
    axes[0].set_title("All-channel RMS motion magnitude")
    axes[0].set_ylabel("RMS amplitude")
    axes[1].set_title(f"Baseline-most-energetic fall channel: {SC_COLS[channel]}")
    axes[1].set_ylabel("Amplitude")
    axes[1].set_xlabel("Time (s)")
    figure.suptitle(f"Causal Butterworth cutoff comparison: {source}")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def main():
    args = parse_args()
    cutoffs = sorted(set(float(value) for value in args.cutoffs))
    baseline_cutoff = float(args.baseline_cutoff)
    if any(value <= 0 for value in cutoffs):
        raise ValueError("All cutoffs must be greater than zero")
    if baseline_cutoff not in cutoffs:
        raise ValueError("--baseline-cutoff must also appear in --cutoffs")

    annotations = read_annotations(args.annotations)
    rows = []
    for source, interval in sorted(annotations.items()):
        path = args.data_root / source
        frame = load_trial(path)
        interpolated, fs, _ = interpolate_trial(frame)
        if interpolated is None:
            raise ValueError(f"Interpolation failed for {source}")
        dc_removed = remove_dc(interpolated, fs)
        times = np.arange(len(dc_removed), dtype=np.float64) / fs
        event_mask = (times >= interval[0]) & (times < interval[1])
        outside_mask = ~event_mask
        if not event_mask.any():
            raise ValueError(f"Fall interval contains no samples for {source}")

        signals = {
            cutoff: butterworth_lpf(
                dc_removed,
                fs,
                cutoff=cutoff,
                order=BUTTER_ORDER,
            )
            for cutoff in cutoffs
        }
        baseline = signals[baseline_cutoff]
        baseline_event = baseline[event_mask]
        baseline_aggregate = np.sqrt(
            np.mean(np.square(baseline_event), axis=1)
        )
        baseline_peak_index = int(np.argmax(baseline_aggregate))

        for cutoff, signal in signals.items():
            event = signal[event_mask]
            outside = signal[outside_mask]
            aggregate = np.sqrt(np.mean(np.square(event), axis=1))
            event_rms = rms(event)
            outside_rms = rms(outside) if outside.size else 0.0
            difference_rms = rms(event - baseline_event)
            rows.append(
                {
                    "source_csv": source,
                    "activity": Path(source).parts[0],
                    "cutoff_hz": cutoff,
                    "filter_order": BUTTER_ORDER,
                    "causal": True,
                    "sample_rate_hz": float(fs),
                    "event_start_sec": float(interval[0]),
                    "event_end_sec": float(interval[1]),
                    "event_energy": energy(event),
                    "event_rms": event_rms,
                    "event_peak_rms": float(np.max(aggregate)),
                    "event_contrast": float(
                        event_rms / max(outside_rms, np.finfo(float).eps)
                    ),
                    "event_energy_vs_baseline_pct": safe_ratio(
                        energy(event), energy(baseline_event)
                    ),
                    "event_peak_rms_vs_baseline_pct": safe_ratio(
                        np.max(aggregate), np.max(baseline_aggregate)
                    ),
                    "event_correlation_with_baseline": correlation(
                        event, baseline_event
                    ),
                    "event_nrmse_vs_baseline_pct": safe_ratio(
                        difference_rms, rms(baseline_event)
                    ),
                    "event_peak_time_shift_sec": float(
                        (int(np.argmax(aggregate)) - baseline_peak_index) / fs
                    ),
                }
            )

        if args.plots:
            safe_name = source.replace("/", "__").replace(".csv", ".png")
            save_plot(
                args.out / "fall_traces" / safe_name,
                source,
                times,
                interval,
                signals,
                baseline_cutoff,
            )

    args.out.mkdir(parents=True, exist_ok=True)
    summary = summarize(rows, cutoffs)
    payload = {
        "design": (
            "same raw OPI fall trials, interpolation, causal EMA, and "
            "fourth-order causal Butterworth implementation; cutoff only varies"
        ),
        "cutoffs_hz": cutoffs,
        "baseline_cutoff_hz": baseline_cutoff,
        "fall_annotations": str(args.annotations.resolve()),
        "summary": summary,
        "trials": rows,
    }
    json_path = args.out / "signal_preservation.json"
    csv_path = args.out / "signal_preservation.csv"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved: {json_path}")
    print(f"Saved: {csv_path}")
    if args.plots:
        print(f"Saved {len(annotations)} plots under: {args.out / 'fall_traces'}")
    for cutoff in cutoffs:
        item = summary[str(cutoff)]
        print(
            f"{cutoff:g} Hz: median/minimum event energy vs "
            f"{baseline_cutoff:g} Hz = "
            f"{item['median_event_energy_vs_baseline_pct']:.2f}% / "
            f"{item['minimum_event_energy_vs_baseline_pct']:.2f}%"
        )


if __name__ == "__main__":
    main()
