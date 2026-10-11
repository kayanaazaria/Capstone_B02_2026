#!/usr/bin/env python3
"""Read-only acquisition-quality inspection for per-trial CSI CSV files.

This measures recording/schema problems only. It never judges CSI waveform
content, preprocesses samples, or modifies source CSV files.

The repository firmware sends and receives the sequence as uint32_t. Forward
transitions give exact missing-packet counts. Decreases are reported separately
because a CSV alone cannot distinguish a true uint32 wrap from a TX reset; no
arbitrary reset threshold is invented.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

SC_COLS = [f"sc_{i:03d}" for i in range(56)]
REQUIRED_COLUMNS = ["seq", "timestamp_us", "rssi", *SC_COLS]

# Locked preprocessing-v1 acquisition gate. This inspector only flags trials.
MAX_DURATION_SEC = 6.0
MIN_SAMPLE_RATE_HZ = 30.0
EXPECTED_TRIAL_SEC = 4.0
MIN_EXPECTED_ROWS = int(EXPECTED_TRIAL_SEC * MIN_SAMPLE_RATE_HZ)

# firmware/esp-csi-tx/main/app_main.c declares the counter as uint32_t.
SEQUENCE_MODULUS = 1 << 32
DEFAULT_LARGE_GAP_MS = 100.0
DEFAULT_GAP_MEDIAN_MULTIPLIER = 5.0
DIAGNOSTICS_PATH = (
    Path(__file__).resolve().parents[1]
    / "diagnostics"
    / "opi_dataset_quality.csv"
)


@dataclass
class TrialQuality:
    path: Path
    activity: str
    rows: int = 0
    malformed_rows: int = 0
    missing_columns: list[str] = field(default_factory=list)
    unexpected_columns: list[str] = field(default_factory=list)
    duplicate_columns: list[str] = field(default_factory=list)
    invalid_numeric_cells: int = 0
    nonfinite_cells: int = 0
    valid_timestamps: int = 0
    duration_sec: float | None = None
    sample_rate_hz: float | None = None
    duplicate_timestamps: int = 0
    decreasing_timestamps: int = 0
    large_timestamp_gaps: int = 0
    median_timestamp_gap_ms: float | None = None
    mean_timestamp_gap_ms: float | None = None
    std_timestamp_gap_ms: float | None = None
    max_timestamp_gap_ms: float | None = None
    valid_sequences: int = 0
    sequence_duplicates: int = 0
    sequence_backward: int = 0
    sequence_out_of_range: int = 0
    sequence_gap_transitions: int = 0
    missing_packets: int = 0
    sequence_loss_pct: float | None = None
    valid_rssi: int = 0
    rssi_mean: float | None = None
    rssi_std: float | None = None
    rssi_min: float | None = None
    rssi_max: float | None = None
    abnormal_rssi: int = 0
    flags: list[str] = field(default_factory=list)


def parse_number(value: str, integer: bool = False):
    """Return (number, error_kind), separating non-numeric and NaN/Inf."""
    try:
        number = float(value.strip())
    except (AttributeError, TypeError, ValueError):
        return None, "invalid"
    if not math.isfinite(number):
        return None, "nonfinite"
    if integer and not number.is_integer():
        return None, "invalid"
    return (int(number) if integer else number), None


def percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def inspect_trial(path: Path, root: Path, gap_ms: float, gap_mult: float) -> TrialQuality:
    try:
        activity = path.relative_to(root).parts[0]
    except (ValueError, IndexError):
        activity = path.parent.name
    result = TrialQuality(path, activity)
    timestamps: list[int] = []
    sequences: list[int] = []
    rssi_values: list[float] = []

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            try:
                header = next(reader)
            except StopIteration:
                result.flags.append("empty_file")
                return result
            counts = Counter(header)
            result.duplicate_columns = sorted(n for n, count in counts.items() if count > 1)
            result.missing_columns = [n for n in REQUIRED_COLUMNS if n not in counts]
            result.unexpected_columns = [n for n in header if n not in REQUIRED_COLUMNS]
            indexes = {name: i for i, name in enumerate(header)}

            for row in reader:
                result.rows += 1
                if len(row) != len(header):
                    result.malformed_rows += 1
                    continue
                parsed = {}
                for name in REQUIRED_COLUMNS:
                    if name not in indexes:
                        continue
                    value, error = parse_number(
                        row[indexes[name]], integer=name in ("seq", "timestamp_us")
                    )
                    if error == "invalid":
                        result.invalid_numeric_cells += 1
                    elif error == "nonfinite":
                        result.nonfinite_cells += 1
                    else:
                        parsed[name] = value
                if isinstance(parsed.get("timestamp_us"), int):
                    timestamps.append(parsed["timestamp_us"])
                if isinstance(parsed.get("seq"), int):
                    sequences.append(parsed["seq"])
                if isinstance(parsed.get("rssi"), (int, float)):
                    rssi_values.append(float(parsed["rssi"]))
    except (OSError, csv.Error, UnicodeError) as exc:
        result.flags.append(f"read_error={type(exc).__name__}")
        return result

    if result.missing_columns:
        result.flags.append(f"missing_columns={len(result.missing_columns)}")
    if result.unexpected_columns:
        result.flags.append(f"unexpected_columns={len(result.unexpected_columns)}")
    if result.duplicate_columns:
        result.flags.append(f"duplicate_columns={len(result.duplicate_columns)}")
    if result.rows == 0:
        result.flags.append("no_data_rows")
    elif result.rows < MIN_EXPECTED_ROWS:
        result.flags.append(f"low_row_count={result.rows}<{MIN_EXPECTED_ROWS}")
    if result.malformed_rows:
        result.flags.append(f"malformed_rows={result.malformed_rows}")
    if result.invalid_numeric_cells:
        result.flags.append(f"invalid_numeric={result.invalid_numeric_cells}")
    if result.nonfinite_cells:
        result.flags.append(f"nan_or_inf={result.nonfinite_cells}")
    analyse_timestamps(result, timestamps, gap_ms, gap_mult)
    analyse_sequences(result, sequences)
    analyse_rssi(result, rssi_values)
    return result


def analyse_timestamps(
    result: TrialQuality, timestamps: Sequence[int], gap_ms: float, gap_mult: float
) -> None:
    result.valid_timestamps = len(timestamps)
    if len(timestamps) < 2:
        result.flags.append("insufficient_valid_timestamps")
        return
    deltas = [b - a for a, b in zip(timestamps, timestamps[1:])]
    result.duplicate_timestamps = sum(delta == 0 for delta in deltas)
    result.decreasing_timestamps = sum(delta < 0 for delta in deltas)
    positive = [delta for delta in deltas if delta > 0]
    duration_us = max(timestamps) - min(timestamps)
    result.duration_sec = duration_us / 1_000_000.0
    if duration_us > 0:
        result.sample_rate_hz = (len(timestamps) - 1) / result.duration_sec
    if positive:
        median_us = statistics.median(positive)
        result.median_timestamp_gap_ms = median_us / 1000.0
        result.mean_timestamp_gap_ms = statistics.fmean(positive) / 1000.0
        result.std_timestamp_gap_ms = statistics.pstdev(positive) / 1000.0
        result.max_timestamp_gap_ms = max(positive) / 1000.0
        threshold_us = max(gap_ms * 1000.0, gap_mult * median_us)
        result.large_timestamp_gaps = sum(delta > threshold_us for delta in positive)
    if result.duration_sec > MAX_DURATION_SEC:
        result.flags.append(f"duration={result.duration_sec:.3f}s>{MAX_DURATION_SEC:g}s")
    if result.sample_rate_hz is not None and result.sample_rate_hz < MIN_SAMPLE_RATE_HZ:
        result.flags.append(f"sample_rate={result.sample_rate_hz:.1f}Hz<{MIN_SAMPLE_RATE_HZ:g}Hz")
    if result.duplicate_timestamps:
        result.flags.append(f"duplicate_timestamps={result.duplicate_timestamps}")
    if result.decreasing_timestamps:
        result.flags.append(f"decreasing_timestamps={result.decreasing_timestamps}")
    if result.large_timestamp_gaps:
        result.flags.append(f"large_timestamp_gaps={result.large_timestamp_gaps}")


def analyse_sequences(result: TrialQuality, sequences: Sequence[int]) -> None:
    result.valid_sequences = len(sequences)
    in_range = [0 <= value < SEQUENCE_MODULUS for value in sequences]
    result.sequence_out_of_range = sum(not valid for valid in in_range)
    for previous, current, previous_valid, current_valid in zip(
        sequences, sequences[1:], in_range, in_range[1:]
    ):
        if not (previous_valid and current_valid):
            continue
        delta = current - previous
        if delta == 0:
            result.sequence_duplicates += 1
        elif delta < 0:
            # A CSV alone cannot distinguish uint32 wrap from transmitter reset.
            result.sequence_backward += 1
        elif delta > 1:
            result.sequence_gap_transitions += 1
            result.missing_packets += delta - 1
    if sequences:
        denominator = len(sequences) + result.missing_packets
        result.sequence_loss_pct = 100.0 * result.missing_packets / denominator
    if result.sequence_out_of_range:
        result.flags.append(f"sequence_out_of_uint32_range={result.sequence_out_of_range}")
    if result.sequence_duplicates:
        result.flags.append(f"duplicate_sequences={result.sequence_duplicates}")
    if result.sequence_backward:
        result.flags.append(f"backward_sequence_transitions={result.sequence_backward}")


def analyse_rssi(result: TrialQuality, values: Sequence[float]) -> None:
    # Broad firmware-field validity check, not signal-strength outlier removal.
    result.valid_rssi = len(values)
    if values:
        result.rssi_mean = statistics.fmean(values)
        result.rssi_std = statistics.pstdev(values)
        result.rssi_min = min(values)
        result.rssi_max = max(values)
    result.abnormal_rssi = sum(value < -128 or value > 0 for value in values)
    if result.abnormal_rssi:
        result.flags.append(f"abnormal_rssi={result.abnormal_rssi}")


def write_diagnostics_csv(
    output_path: Path, root: Path, results: Sequence[TrialQuality]
) -> None:
    """Write one acquisition-QC record per source trial; never alter inputs."""
    fieldnames = [
        "trial_path",
        "activity",
        "filename",
        "row_count",
        "valid_timestamp_count",
        "duration_sec",
        "effective_sample_rate_hz",
        "timestamp_gap_median_ms",
        "timestamp_gap_mean_ms",
        "timestamp_gap_std_ms",
        "timestamp_gap_max_ms",
        "large_timestamp_gap_count",
        "duplicate_timestamp_count",
        "non_increasing_timestamp_count",
        "decreasing_timestamp_count",
        "valid_sequence_count",
        "sequence_gap_event_count",
        "estimated_missing_packet_count",
        "sequence_loss_pct",
        "duplicate_sequence_count",
        "backward_or_wrap_transition_count",
        "sequence_out_of_uint32_range_count",
        "valid_rssi_count",
        "rssi_mean_dbm",
        "rssi_std_db",
        "rssi_min_dbm",
        "rssi_max_dbm",
        "abnormal_rssi_count",
        "malformed_row_count",
        "invalid_numeric_cell_count",
        "nonfinite_cell_count",
        "missing_column_count",
        "missing_columns",
        "extra_column_count",
        "extra_columns",
        "duplicate_column_count",
        "duplicate_columns",
        "qc_status",
        "qc_flags",
    ]

    def rounded(value: float | None) -> str | float:
        return "" if value is None else round(value, 6)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "trial_path": result.path.relative_to(root).as_posix(),
                    "activity": result.activity,
                    "filename": result.path.name,
                    "row_count": result.rows,
                    "valid_timestamp_count": result.valid_timestamps,
                    "duration_sec": rounded(result.duration_sec),
                    "effective_sample_rate_hz": rounded(result.sample_rate_hz),
                    "timestamp_gap_median_ms": rounded(result.median_timestamp_gap_ms),
                    "timestamp_gap_mean_ms": rounded(result.mean_timestamp_gap_ms),
                    "timestamp_gap_std_ms": rounded(result.std_timestamp_gap_ms),
                    "timestamp_gap_max_ms": rounded(result.max_timestamp_gap_ms),
                    "large_timestamp_gap_count": result.large_timestamp_gaps,
                    "duplicate_timestamp_count": result.duplicate_timestamps,
                    "non_increasing_timestamp_count": (
                        result.duplicate_timestamps + result.decreasing_timestamps
                    ),
                    "decreasing_timestamp_count": result.decreasing_timestamps,
                    "valid_sequence_count": result.valid_sequences,
                    "sequence_gap_event_count": result.sequence_gap_transitions,
                    "estimated_missing_packet_count": result.missing_packets,
                    "sequence_loss_pct": rounded(result.sequence_loss_pct),
                    "duplicate_sequence_count": result.sequence_duplicates,
                    "backward_or_wrap_transition_count": result.sequence_backward,
                    "sequence_out_of_uint32_range_count": result.sequence_out_of_range,
                    "valid_rssi_count": result.valid_rssi,
                    "rssi_mean_dbm": rounded(result.rssi_mean),
                    "rssi_std_db": rounded(result.rssi_std),
                    "rssi_min_dbm": rounded(result.rssi_min),
                    "rssi_max_dbm": rounded(result.rssi_max),
                    "abnormal_rssi_count": result.abnormal_rssi,
                    "malformed_row_count": result.malformed_rows,
                    "invalid_numeric_cell_count": result.invalid_numeric_cells,
                    "nonfinite_cell_count": result.nonfinite_cells,
                    "missing_column_count": len(result.missing_columns),
                    "missing_columns": ";".join(result.missing_columns),
                    "extra_column_count": len(result.unexpected_columns),
                    "extra_columns": ";".join(result.unexpected_columns),
                    "duplicate_column_count": len(result.duplicate_columns),
                    "duplicate_columns": ";".join(result.duplicate_columns),
                    "qc_status": "REVIEW" if result.flags else "OK",
                    "qc_flags": ";".join(result.flags),
                }
            )


def percentile_summary(values: Iterable[float]) -> str:
    collected = list(values)
    if not collected:
        return "n/a"
    return (
        f"min={min(collected):.2f}, median={statistics.median(collected):.2f}, "
        f"p95={percentile(collected, 0.95):.2f}, max={max(collected):.2f}"
    )


def fmt(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def print_summary(
    root: Path,
    results: Sequence[TrialQuality],
    gap_ms: float,
    gap_mult: float,
) -> None:
    reviewed = [result for result in results if result.flags]
    print("CSI DATASET ACQUISITION-QUALITY INSPECTION")
    print(f"Dataset: {root}")
    print(f"CSV trials: {len(results)} | OK: {len(results) - len(reviewed)} | REVIEW: {len(reviewed)}")
    print("Source CSVs modified: no")
    print()
    print("Sequence interpretation")
    print(f"  Firmware counter: uint32 (modulus {SEQUENCE_MODULUS})")
    print("  Missing packets: counted only on positive forward transitions")
    print("  Backward transitions: ambiguous wrap/reset; reported but not counted as loss")
    print("  No maximum-missing/reset threshold is applied")
    print()
    print("Review rules")
    print(f"  Locked gate metrics: duration > {MAX_DURATION_SEC:g}s; sample rate < {MIN_SAMPLE_RATE_HZ:g}Hz")
    print(f"  Low row count: < {MIN_EXPECTED_ROWS} (4s x 30Hz reference)")
    print(f"  Large timestamp gap: > max({gap_ms:g}ms, {gap_mult:g}x median positive gap)")
    print()

    groups: dict[str, list[TrialQuality]] = defaultdict(list)
    for result in results:
        groups[result.activity].append(result)
    print("Per-activity summary")
    print("  activity              trials  review  rows(min-med-max)  rate Hz(median)  seq loss %(median)")
    for activity, group in sorted(groups.items()):
        rows = sorted(result.rows for result in group)
        rates = [r.sample_rate_hz for r in group if r.sample_rate_hz is not None]
        losses = [r.sequence_loss_pct for r in group if r.sequence_loss_pct is not None]
        row_text = f"{rows[0]}-{statistics.median(rows):.0f}-{rows[-1]}"
        print(
            f"  {activity:<21} {len(group):>6}  {sum(bool(r.flags) for r in group):>6}  "
            f"{row_text:>17}  {fmt(statistics.median(rates) if rates else None, 1):>15}  "
            f"{fmt(statistics.median(losses) if losses else None, 1):>19}"
        )
    print()
    print("Dataset metric ranges")
    print("  duration seconds: " + percentile_summary(r.duration_sec for r in results if r.duration_sec is not None))
    print("  effective rate Hz: " + percentile_summary(r.sample_rate_hz for r in results if r.sample_rate_hz is not None))
    print("  sequence loss %: " + percentile_summary(r.sequence_loss_pct for r in results if r.sequence_loss_pct is not None))
    print("  maximum timestamp gap ms: " + percentile_summary(r.max_timestamp_gap_ms for r in results if r.max_timestamp_gap_ms is not None))
    print()

    totals = (
        ("data rows", sum(r.rows for r in results)),
        ("malformed CSV rows", sum(r.malformed_rows for r in results)),
        ("invalid numeric cells", sum(r.invalid_numeric_cells for r in results)),
        ("NaN/Inf cells", sum(r.nonfinite_cells for r in results)),
        ("duplicate timestamps", sum(r.duplicate_timestamps for r in results)),
        ("decreasing timestamps", sum(r.decreasing_timestamps for r in results)),
        ("large timestamp gaps", sum(r.large_timestamp_gaps for r in results)),
        ("forward sequence-gap transitions", sum(r.sequence_gap_transitions for r in results)),
        ("estimated missing packets", sum(r.missing_packets for r in results)),
        ("duplicate sequences", sum(r.sequence_duplicates for r in results)),
        ("backward sequence transitions", sum(r.sequence_backward for r in results)),
        ("abnormal RSSI cells", sum(r.abnormal_rssi for r in results)),
    )
    print("Acquisition issue totals")
    for label, value in totals:
        print(f"  {label}: {value}")

    if reviewed:
        print()
        print("Trials flagged for manual review (no files changed)")
        for result in reviewed:
            relative = result.path.relative_to(root)
            print(
                f"  REVIEW {relative} | rows={result.rows} duration={fmt(result.duration_sec, 3)}s "
                f"rate={fmt(result.sample_rate_hz, 1)}Hz missing={result.missing_packets} "
                f"loss={fmt(result.sequence_loss_pct, 1)}% max_gap={fmt(result.max_timestamp_gap_ms, 1)}ms "
                f"| {', '.join(result.flags)}"
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Measure CSI acquisition quality without modifying source CSVs."
    )
    parser.add_argument("dataset", nargs="?", default="dataset_opi", type=Path)
    parser.add_argument("--output", type=Path, default=None, help="Diagnostics CSV filename or path.")
    parser.add_argument("--large-gap-ms", type=float, default=DEFAULT_LARGE_GAP_MS)
    parser.add_argument(
        "--gap-median-multiplier", type=float, default=DEFAULT_GAP_MEDIAN_MULTIPLIER
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.dataset.resolve()
    if args.large_gap_ms <= 0 or args.gap_median_multiplier <= 0:
        print("error: timestamp-gap thresholds must be positive", file=sys.stderr)
        return 2
    if not root.is_dir():
        print(f"error: dataset directory not found: {root}", file=sys.stderr)
        return 2
    paths = sorted(path for path in root.rglob("*.csv") if path.is_file())
    if not paths:
        print(f"error: no CSV files found under: {root}", file=sys.stderr)
        return 2
    results = [inspect_trial(path, root, args.large_gap_ms, args.gap_median_multiplier) for path in paths]
    if args.output is None:
        if root.name == "dataset_opi":
            output_path = DIAGNOSTICS_PATH.parent / "opi_dataset_quality.csv"
        else:
            output_path = DIAGNOSTICS_PATH.parent / f"{root.name}_quality.csv"
    else:
        output_path = args.output
        if output_path.parent == Path("."):
            output_path = DIAGNOSTICS_PATH.parent / output_path

    write_diagnostics_csv(output_path, root, results)
    print_summary(root, results, args.large_gap_ms, args.gap_median_multiplier)
    print()
    print(f"Diagnostics CSV: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
