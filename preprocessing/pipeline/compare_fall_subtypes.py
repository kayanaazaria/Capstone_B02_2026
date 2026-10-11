#!/usr/bin/env python3
"""
compare_fall_subtypes.py — Batch diagnostic for fall subtype comparison
======================================================================

Capstone Fall Detection DTETI UGM 2026 | B-02 | P2

Compares fall subclasses (e.g. fall_forward, fall_backward,
fall_sideways, fall_sitting) using the SAME per-trial preprocessing
path used by preprocess_pipeline_v1.py:

    load
    -> interpolate
    -> quality gate
    -> DC removal
    -> Butterworth LPF
    -> aggregate CSI energy
    -> active-phase detection

The purpose is diagnostic, not to create a second version of the
production detector.

For each trial, the script reports intermediate quantities that explain
why detect_active_phase() did or did not produce a final span:

    baseline_mean
        Mean aggregate CSI energy during the first baseline second.

    baseline_std
        Standard deviation of aggregate CSI energy during the baseline.

    threshold
        baseline_mean + k_std * baseline_std

    peak_energy
        Highest aggregate energy in the trial.

    peak_ratio
        peak_energy / threshold
        > 1  -> at least one sample crossed the threshold
        <= 1 -> no sample crossed the threshold

    longest_run_sec
        Longest contiguous above-threshold run BEFORE minimum-duration
        filtering and BEFORE max-duration truncation.

        This is particularly useful for distinguishing:
            strong but brief peaks
        from:
            sustained above-threshold activity.

    longest_run_start / longest_run_end
        Timing of the longest contiguous above-threshold run.

    above_threshold_pct
        Percentage of samples above the threshold.

    final_span
        The result corresponding to the actual v1 detection logic:
            - qualifying runs must satisfy min_duration_sec
            - the longest qualifying run is selected
            - max_duration_sec truncates the selected run AFTER selection

    status
        OK
        NONE_DETECTED
        REJECTED_DURATION
        REJECTED_SAMPLE_RATE
        TOO_FEW_ROWS
        INTERP_FAILED
        ERROR

Quality gate:
    This matches preprocess_pipeline_v1.py:
        actual_duration <= EXPECTED_TRIAL_SEC * 1.5
        real sample rate >= 30 Hz

Threshold sweep:
    --sweep-k-std can be used to test candidate k_std values for the
    actual "sharp" group. This is an exploratory diagnostic only and
    does not modify PHASE_DETECTION_PARAMS in v1.

Usage:
    python compare_fall_subtypes.py --data ./dataset

    python compare_fall_subtypes.py \
        --data ./dataset \
        --classes fall_forward fall_backward fall_sideways fall_sitting

    python compare_fall_subtypes.py \
        --data ./dataset \
        --sweep-k-std 2.0 2.5 3.0 3.5 4.0

    python compare_fall_subtypes.py \
        --data ./dataset \
        --out fall_subtype_comparison.csv
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .preprocess_pipeline_v1 import (
    load_trial, interpolate_trial, remove_dc, butterworth_lpf, detect_active_phase,
    CLASS_PHASE_GROUP, PHASE_DETECTION_PARAMS, EXPECTED_TRIAL_SEC,
)

# ─────────────────────────────────────────────────────────────
# Quality gate
# ─────────────────────────────────────────────────────────────

def check_quality_gate(diag: dict, fs: float) -> dict:
    """
    Reproduce the quality-gate logic from preprocess_pipeline_v1.py.

    The production v1 pipeline rejects a trial when:
        actual_duration > EXPECTED_TRIAL_SEC * 1.5
    OR:
        real_rate < 30 Hz
    """
    actual_duration = (
        diag["n_interp_samples"] / fs
        if fs > 0
        else 0.0
    )

    real_rate = (
        diag["n_real_samples"] / actual_duration
        if actual_duration > 0
        else 0.0
    )

    duration_limit = EXPECTED_TRIAL_SEC * 1.5

    duration_ok = actual_duration <= duration_limit
    sample_rate_ok = real_rate >= 30.0

    return {
        "actual_duration": actual_duration,
        "real_rate": real_rate,
        "duration_limit": duration_limit,
        "duration_ok": duration_ok,
        "sample_rate_ok": sample_rate_ok,
        "passed": duration_ok and sample_rate_ok,
    }


# ─────────────────────────────────────────────────────────────
# Detection diagnostics
# ─────────────────────────────────────────────────────────────

def diagnose_active_phase(
    signal: np.ndarray,
    fs: float,
    baseline_sec: float = 1.0,
    k_std: float = 4.0,
    min_duration_sec: float = 0.2,
    max_duration_sec: float = None,
):
    """
    Returns:
        dict containing baseline statistics, threshold crossing
        information, longest run information, and diagnostic values.
    """
    energy = np.sum(signal ** 2, axis=1)

    n_baseline = max(
        1,
        int(baseline_sec * fs),
    )

    baseline = energy[:n_baseline]

    baseline_mean = float(baseline.mean())
    baseline_std = float(baseline.std())

    threshold = (
        baseline_mean
        + k_std * baseline_std
    )

    peak_idx = int(np.argmax(energy))
    peak_energy = float(energy[peak_idx])
    peak_time = peak_idx / fs

    active_mask = energy > threshold

    n_above_threshold = int(
        np.sum(active_mask)
    )

    above_threshold_pct = (
        100.0 * n_above_threshold / len(energy)
        if len(energy) > 0
        else 0.0
    )

    longest_run_sec = 0.0
    longest_run_start = None
    longest_run_end = None

    if active_mask.any():
        diffs = np.diff(
            np.concatenate(
                (
                    [0],
                    active_mask.astype(int),
                    [0],
                )
            )
        )

        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]

        durations = (
            (ends - starts) / fs
        )

        if len(durations):
            longest_idx = int(
                np.argmax(durations)
            )

            longest_run_sec = float(
                durations[longest_idx]
            )

            longest_run_start = float(
                starts[longest_idx] / fs
            )

            longest_run_end = float(
                ends[longest_idx] / fs
            )

    return {
        "baseline_mean": baseline_mean,
        "baseline_std": baseline_std,
        "threshold": float(threshold),
        "peak_energy": peak_energy,
        "peak_ratio": (
            peak_energy / threshold
            if threshold > 0
            else float("inf")
        ),
        "peak_time": float(peak_time),
        "n_above_threshold": n_above_threshold,
        "above_threshold_pct": float(
            above_threshold_pct
        ),
        "longest_run_sec": longest_run_sec,
        "longest_run_start": longest_run_start,
        "longest_run_end": longest_run_end,
    }


# ─────────────────────────────────────────────────────────────
# Per-trial processing
# ─────────────────────────────────────────────────────────────

def process_one(csv_path: Path):
    """
    Process one trial through the same path used by v1 up through the
    filtered representation and return all relevant metadata.

    Returns:
        dict describing success / rejection / failure, or None only for
        unexpected cases.
    """
    try:
        df = load_trial(csv_path)

        if len(df) < 10:
            return {
                "status": "TOO_FEW_ROWS",
                "error": f"only {len(df)} valid rows",
            }

        signal, fs, diag = interpolate_trial(df)

        if signal is None:
            return {
                "status": "INTERP_FAILED",
                "error": "interpolation returned no signal",
            }

        quality = check_quality_gate(
            diag,
            fs,
        )

        if not quality["duration_ok"]:
            return {
                "status": "REJECTED_DURATION",
                "signal": None,
                "fs": fs,
                "diag": diag,
                "quality": quality,
            }

        if not quality["sample_rate_ok"]:
            return {
                "status": "REJECTED_SAMPLE_RATE",
                "signal": None,
                "fs": fs,
                "diag": diag,
                "quality": quality,
            }

        dc_removed = remove_dc(
            signal,
            fs,
        )

        filtered = butterworth_lpf(
            dc_removed,
            fs,
        )

        return {
            "status": "READY",
            "signal": filtered,
            "fs": fs,
            "diag": diag,
            "quality": quality,
        }

    except Exception as e:
        return {
            "status": "ERROR",
            "error": str(e),
        }


# ─────────────────────────────────────────────────────────────
# One-class / one-k scan
# ─────────────────────────────────────────────────────────────

def scan_class(
    cls: str,
    cls_dir: Path,
    candidate_k_std=None,
):
    """
    Scan all trials belonging to one fall subtype.

    If candidate_k_std is provided, it is used as a diagnostic override
    for the sharp group only. The production PHASE_DETECTION_PARAMS are
    not modified.
    """
    group = CLASS_PHASE_GROUP.get(
        cls,
        "sharp",
    )

    params = dict(
        PHASE_DETECTION_PARAMS.get(
            group,
            {},
        )
    )

    if (
        candidate_k_std is not None
        and group == "sharp"
    ):
        params["k_std"] = candidate_k_std

    csvs = sorted(
        cls_dir.glob("*.csv")
    )

    print(
        f"\n=== {cls} "
        f"(group={group}, params={params}) "
        f"-- {len(csvs)} trials ==="
    )

    print(
        f"{'file':<36} "
        f"{'peak_ratio':>11} "
        f"{'longest':>10} "
        f"{'above_%':>9} "
        f"{'final_span':>19} "
        f"{'status':<25}"
    )

    rows = []

    for csv_path in csvs:
        processed = process_one(
            csv_path
        )

        base_row = {
            "file": csv_path.name,
            "activity": cls,
            "group": group,
            "status": processed.get(
                "status",
                "UNKNOWN",
            ),
            "error": processed.get(
                "error",
                "",
            ),
        }

        # Quality-gate rejection / processing failure
        if processed["status"] != "READY":
            rows.append(base_row)

            print(
                f"{csv_path.name:<36} "
                f"{'-':>11} "
                f"{'-':>10} "
                f"{'-':>9} "
                f"{'-':>19} "
                f"{processed['status']:<25}"
            )
            continue

        signal = processed["signal"]
        fs = processed["fs"]
        quality = processed["quality"]

        # ── Diagnostic intermediate values
        d = diagnose_active_phase(
            signal,
            fs,
            baseline_sec=params.get(
                "baseline_sec",
                1.0,
            ),
            k_std=params.get(
                "k_std",
                4.0,
            ),
            min_duration_sec=params.get(
                "min_duration_sec",
                0.2,
            ),
            max_duration_sec=params.get(
                "max_duration_sec",
                None,
            ),
        )

        # ── Authoritative final result from v1
        final_span = detect_active_phase(
            signal,
            fs,
            **params,
        )

        if final_span is None:
            status = "NONE_DETECTED"
            span_str = "NONE"
        else:
            status = "OK"
            span_str = (
                f"{final_span[0]:.2f}-"
                f"{final_span[1]:.2f}s"
            )

        row = {
            "file": csv_path.name,
            "activity": cls,
            "group": group,
            "actual_duration": round(
                quality["actual_duration"],
                2,
            ),
            "real_rate": round(
                quality["real_rate"],
                1,
            ),
            "baseline_mean": round(
                d["baseline_mean"],
                4,
            ),
            "baseline_std": round(
                d["baseline_std"],
                4,
            ),
            "threshold": round(
                d["threshold"],
                4,
            ),
            "peak_energy": round(
                d["peak_energy"],
                4,
            ),
            "peak_ratio": round(
                d["peak_ratio"],
                4,
            ),
            "peak_time": round(
                d["peak_time"],
                4,
            ),
            "n_above_threshold": d[
                "n_above_threshold"
            ],
            "above_threshold_pct": round(
                d["above_threshold_pct"],
                4,
            ),
            "longest_run_sec": round(
                d["longest_run_sec"],
                4,
            ),
            "longest_run_start": (
                None
                if d["longest_run_start"] is None
                else round(
                    d["longest_run_start"],
                    4,
                )
            ),
            "longest_run_end": (
                None
                if d["longest_run_end"] is None
                else round(
                    d["longest_run_end"],
                    4,
                )
            ),
            "onset": (
                None
                if final_span is None
                else round(
                    final_span[0],
                    4,
                )
            ),
            "offset": (
                None
                if final_span is None
                else round(
                    final_span[1],
                    4,
                )
            ),
            "duration": (
                None
                if final_span is None
                else round(
                    final_span[1] - final_span[0],
                    4,
                )
            ),
            "status": status,
            "error": "",
        }

        rows.append(row)

        print(
            f"{csv_path.name:<36} "
            f"{d['peak_ratio']:>11.2f} "
            f"{d['longest_run_sec']:>9.2f}s "
            f"{d['above_threshold_pct']:>8.2f}% "
            f"{span_str:>19} "
            f"{status:<25}"
        )

    return rows


# ─────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────

def summarize_class(rows):
    """
    Print a compact summary for a class.
    """
    processed = [
        r for r in rows
        if r.get("status")
        not in (
            "TOO_FEW_ROWS",
            "INTERP_FAILED",
            "ERROR",
            "REJECTED_DURATION",
            "REJECTED_SAMPLE_RATE",
        )
    ]

    detected = [
        r for r in processed
        if r.get("status") == "OK"
    ]

    none_detected = [
        r for r in processed
        if r.get("status") == "NONE_DETECTED"
    ]

    rejected_duration = [
        r for r in rows
        if r.get("status")
        == "REJECTED_DURATION"
    ]

    rejected_rate = [
        r for r in rows
        if r.get("status")
        == "REJECTED_SAMPLE_RATE"
    ]

    if processed:
        peak_ratios = [
            r["peak_ratio"]
            for r in processed
        ]

        longest_runs = [
            r["longest_run_sec"]
            for r in processed
        ]

        print(
            f"\n  processed: {len(processed)}"
        )
        print(
            f"  detected:  {len(detected)}"
        )
        print(
            f"  no span:   {len(none_detected)}"
        )

        print(
            f"  peak_ratio: "
            f"mean={np.mean(peak_ratios):.2f}, "
            f"median={np.median(peak_ratios):.2f}, "
            f"min={np.min(peak_ratios):.2f}, "
            f"max={np.max(peak_ratios):.2f}"
        )

        print(
            f"  longest run: "
            f"mean={np.mean(longest_runs):.2f}s, "
            f"median={np.median(longest_runs):.2f}s, "
            f"min={np.min(longest_runs):.2f}s, "
            f"max={np.max(longest_runs):.2f}s"
        )

    if rejected_duration:
        print(
            f"  rejected duration: "
            f"{len(rejected_duration)}"
        )

    if rejected_rate:
        print(
            f"  rejected sample rate: "
            f"{len(rejected_rate)}"
        )


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=(
            "Compare fall subtypes using the current "
            "preprocess_pipeline_v1 phase-detection logic."
        )
    )

    ap.add_argument(
        "--data",
        required=True,
        help=(
            "dataset root "
            "(one folder per activity)"
        ),
    )

    ap.add_argument(
        "--classes",
        nargs="+",
        default=[
            "fall_forward",
            "fall_backward",
            "fall_sideways",
            "fall_sitting",
        ],
        help=(
            "fall_* subclasses to compare"
        ),
    )

    ap.add_argument(
        "--out",
        default=None,
        help=(
            "output CSV path. "
            "If omitted, results are not saved."
        ),
    )

    ap.add_argument(
        "--sweep-k-std",
        nargs="+",
        type=float,
        default=None,
        help=(
            "exploratory k_std sweep for the actual "
            "'sharp' group, e.g. "
            "--sweep-k-std 2.0 2.5 3.0 3.5 4.0"
        ),
    )

    args = ap.parse_args()

    data_root = Path(
        args.data
    )

    all_rows = []

    # ─────────────────────────────────────────────────────────
    # Default run using the exact v1 parameters
    # ─────────────────────────────────────────────────────────
    if args.sweep_k_std is None:
        print(
            "============================================================"
        )
        print(
            "Fall subtype comparison — current v1 parameters"
        )
        print(
            "============================================================"
        )

        for cls in args.classes:
            cls_dir = (
                data_root / cls
            )

            if not cls_dir.is_dir():
                print(
                    f"\n[SKIP] {cls}: "
                    f"no folder at {cls_dir}"
                )
                continue

            rows = scan_class(
                cls,
                cls_dir,
            )

            summarize_class(rows)

            all_rows.extend(rows)

    # ─────────────────────────────────────────────────────────
    # k_std sweep
    # ─────────────────────────────────────────────────────────
    else:
        print(
            "============================================================"
        )
        print(
            "Fall subtype comparison — exploratory sharp k_std sweep"
        )
        print(
            "============================================================"
        )

        for candidate in args.sweep_k_std:
            print(
                f"\n\n######## "
                f"sharp k_std={candidate:.2f} "
                f"########"
            )

            for cls in args.classes:
                cls_dir = (
                    data_root / cls
                )

                if not cls_dir.is_dir():
                    print(
                        f"[SKIP] {cls}: "
                        f"no folder at {cls_dir}"
                    )
                    continue

                rows = scan_class(
                    cls,
                    cls_dir,
                    candidate_k_std=candidate,
                )

                summarize_class(rows)

                for row in rows:
                    row["k_std_candidate"] = candidate

                all_rows.extend(rows)

        # ── Overall sweep summary
        print(
            "\n============================================================"
        )
        print(
            "Summary across k_std candidates"
        )
        print(
            "============================================================"
        )

        print(
            f"{'candidate':>10} "
            f"{'class':<20} "
            f"{'% no-span':>10} "
            f"{'median peak_ratio':>19} "
            f"{'median longest':>17}"
        )

        for candidate in args.sweep_k_std:
            for cls in args.classes:
                subset = [
                    r for r in all_rows
                    if r.get("activity") == cls
                    and r.get(
                        "k_std_candidate"
                    ) == candidate
                    and r.get("status")
                    in ("OK", "NONE_DETECTED")
                ]

                if not subset:
                    continue

                n_none = sum(
                    r["status"]
                    == "NONE_DETECTED"
                    for r in subset
                )

                pct_none = (
                    100.0 * n_none / len(subset)
                )

                median_peak = np.median(
                    [
                        r["peak_ratio"]
                        for r in subset
                    ]
                )

                median_longest = np.median(
                    [
                        r["longest_run_sec"]
                        for r in subset
                    ]
                )

                print(
                    f"{candidate:>10.2f} "
                    f"{cls:<20} "
                    f"{pct_none:>9.1f}% "
                    f"{median_peak:>19.2f} "
                    f"{median_longest:>16.2f}s"
                )

    # ─────────────────────────────────────────────────────────
    # Save CSV
    # ─────────────────────────────────────────────────────────
    if args.out:
        fieldnames = [
            "file",
            "activity",
            "group",
            "actual_duration",
            "real_rate",
            "baseline_mean",
            "baseline_std",
            "threshold",
            "peak_energy",
            "peak_ratio",
            "peak_time",
            "n_above_threshold",
            "above_threshold_pct",
            "longest_run_sec",
            "longest_run_start",
            "longest_run_end",
            "onset",
            "offset",
            "duration",
            "k_std_candidate",
            "status",
            "error",
        ]

        with open(
            args.out,
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )

            writer.writeheader()
            writer.writerows(
                all_rows
            )

        print(
            f"\n[SAVED] {args.out}"
        )


if __name__ == "__main__":
    main()