#!/usr/bin/env python3
"""
phase_detection_report.py — Batch phase-detection sanity scan
================================================================
Capstone Fall Detection DTETI UGM 2026 | B-02 | P2

Runs detect_active_phase() across EVERY trial in the dataset (same load ->
interpolate -> DC-removal -> filter chain the real pipeline uses) and
reports a summary + flags anomalies. This is the cheap first pass --
inspect_trial.py is the expensive, one-file-at-a-time visual ground truth.
Run this first, then only inspect_trial.py the files flagged here.

Usage:
    python phase_detection_report.py --data ./dataset
    python phase_detection_report.py --data ./dataset --out report.csv
"""
import argparse
import csv
from collections import Counter
from pathlib import Path

from preprocess_pipeline_v1 import (
    load_trial,
    interpolate_trial,
    remove_dc,
    butterworth_lpf,
    detect_active_phase,
    CLASS_PHASE_GROUP,
    PHASE_DETECTION_PARAMS,
    EXPECTED_TRIAL_SEC,
)


# ─────────────────────────────────────────────────────────────
# Quality gate
# ─────────────────────────────────────────────────────────────

def check_quality_gate(diag: dict, fs: float) -> dict:
    """
    Reproduce the quality-gate logic from preprocess_pipeline_v1.py.

    The real pipeline rejects a trial when:
        actual_duration > EXPECTED_TRIAL_SEC * 1.5
    OR:
        real sample rate < 30 Hz

    Returns diagnostic information without making any additional
    rejection decisions.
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
# Aggregate detection-energy diagnostics
# ─────────────────────────────────────────────────────────────

def compute_energy_diagnostics(filtered, fs: float, baseline_sec: float = 1.0,
                               k_std: float = 4.0) -> dict:
    """
    Compute the same aggregate energy used internally by
    detect_active_phase():

        energy = np.sum(filtered ** 2, axis=1)

    Also reports the baseline statistics and threshold corresponding
    to:

        baseline.mean() + k_std * baseline.std()

    This function is diagnostic only. The actual detection is still
    performed by detect_active_phase() itself.
    """
    import numpy as np

    energy = np.sum(filtered ** 2, axis=1)

    n_baseline = max(
        1,
        int(baseline_sec * fs),
    )

    baseline = energy[:n_baseline]

    baseline_mean = float(baseline.mean())
    baseline_std = float(baseline.std())
    threshold = baseline_mean + k_std * baseline_std

    peak_idx = int(np.argmax(energy))
    peak_energy = float(energy[peak_idx])
    peak_time = peak_idx / fs

    above_threshold_count = int(np.sum(energy > threshold))
    above_threshold_pct = (
        100.0 * above_threshold_count / len(energy)
        if len(energy) > 0
        else 0.0
    )

    return {
        "energy_baseline_mean": baseline_mean,
        "energy_baseline_std": baseline_std,
        "energy_threshold": float(threshold),
        "energy_peak": peak_energy,
        "energy_peak_time": float(peak_time),
        "energy_above_threshold_pct": float(above_threshold_pct),
    }


# ─────────────────────────────────────────────────────────────
# Per-trial scan
# ─────────────────────────────────────────────────────────────

def scan_trial(path: Path, activity: str) -> dict:
    """
    Run the v1-compatible preprocessing path and return one report row.

    Detection itself is delegated to detect_active_phase(), ensuring
    this report does not accidentally implement a second version of
    the phase detector.
    """
    try:
        # ── Load ──────────────────────────────────────────────
        df = load_trial(path)

        if len(df) < 10:
            return {
                "file": path.name,
                "activity": activity,
                "group": "",
                "status": "TOO_FEW_ROWS",
                "error": "",
            }

        # ── Interpolation ────────────────────────────────────
        signal, fs, diag = interpolate_trial(df)

        if signal is None:
            return {
                "file": path.name,
                "activity": activity,
                "group": "",
                "status": "INTERP_FAILED",
                "error": "",
            }

        # ── Quality gate ─────────────────────────────────────
        quality = check_quality_gate(diag, fs)

        # Important:
        # This matches the real v1 pipeline. If the trial fails here,
        # v1 returns [] and never performs DC removal / filtering /
        # phase detection.
        if not quality["duration_ok"]:
            return {
                "file": path.name,
                "activity": activity,
                "group": "",
                "status": "REJECTED_DURATION",
                "actual_duration": round(
                    quality["actual_duration"], 2
                ),
                "real_rate": round(
                    quality["real_rate"], 1
                ),
                "error": "",
            }

        if not quality["sample_rate_ok"]:
            return {
                "file": path.name,
                "activity": activity,
                "group": "",
                "status": "REJECTED_SAMPLE_RATE",
                "actual_duration": round(
                    quality["actual_duration"], 2
                ),
                "real_rate": round(
                    quality["real_rate"], 1
                ),
                "error": "",
            }

        # ── DC removal ───────────────────────────────────────
        dc = remove_dc(signal, fs)

        # ── Butterworth LPF ─────────────────────────────────
        filtered = butterworth_lpf(dc, fs)

        # ── Activity phase group ─────────────────────────────
        group = CLASS_PHASE_GROUP.get(
            activity,
            "sharp",
        )

        # Static has no phase detection in v1.
        if group is None:
            return {
                "file": path.name,
                "activity": activity,
                "group": "-",
                "actual_duration": round(
                    quality["actual_duration"], 2
                ),
                "real_rate": round(
                    quality["real_rate"], 1
                ),
                "status": "SKIPPED_STATIC",
                "error": "",
            }

        # ── Exact v1 parameters ─────────────────────────────
        params = PHASE_DETECTION_PARAMS[group]

        # ── Aggregate energy diagnostics ─────────────────────
        energy_diag = compute_energy_diagnostics(
            filtered,
            fs,
            baseline_sec=1.0,
            k_std=params["k_std"],
        )

        # ── Exact v1 active-phase detection ─────────────────
        span = detect_active_phase(
            filtered,
            fs,
            **params,
        )

        # ── No detection ────────────────────────────────────
        if span is None:
            return {
                "file": path.name,
                "activity": activity,
                "group": group,
                "actual_duration": round(
                    quality["actual_duration"], 2
                ),
                "real_rate": round(
                    quality["real_rate"], 1
                ),
                "energy_baseline_mean": round(
                    energy_diag["energy_baseline_mean"], 4
                ),
                "energy_baseline_std": round(
                    energy_diag["energy_baseline_std"], 4
                ),
                "energy_threshold": round(
                    energy_diag["energy_threshold"], 4
                ),
                "energy_peak": round(
                    energy_diag["energy_peak"], 4
                ),
                "energy_peak_time": round(
                    energy_diag["energy_peak_time"], 2
                ),
                "energy_above_threshold_pct": round(
                    energy_diag["energy_above_threshold_pct"], 2
                ),
                "status": "NONE_DETECTED",
                "error": "",
            }

        # ── Detection result ────────────────────────────────
        onset, offset = span
        duration = offset - onset

        # These are SANITY-CHECK heuristics only.
        # They do not modify or reject the v1 result.
        flags = []

        if duration < params["min_duration_sec"] * 1.2:
            flags.append("very_short")

        if (
            onset < 0.3
            or onset > EXPECTED_TRIAL_SEC * 0.7
        ):
            flags.append("unusual_onset_timing")

        if duration > EXPECTED_TRIAL_SEC * 0.6:
            flags.append("very_long")

        status = (
            "OK"
            if not flags
            else "FLAG:" + ",".join(flags)
        )

        return {
            "file": path.name,
            "activity": activity,
            "group": group,
            "actual_duration": round(
                quality["actual_duration"], 2
            ),
            "real_rate": round(
                quality["real_rate"], 1
            ),
            "onset": round(onset, 2),
            "offset": round(offset, 2),
            "duration": round(duration, 2),
            "energy_baseline_mean": round(
                energy_diag["energy_baseline_mean"], 4
            ),
            "energy_baseline_std": round(
                energy_diag["energy_baseline_std"], 4
            ),
            "energy_threshold": round(
                energy_diag["energy_threshold"], 4
            ),
            "energy_peak": round(
                energy_diag["energy_peak"], 4
            ),
            "energy_peak_time": round(
                energy_diag["energy_peak_time"], 2
            ),
            "energy_above_threshold_pct": round(
                energy_diag["energy_above_threshold_pct"], 2
            ),
            "status": status,
            "error": "",
        }

    except Exception as e:
        return {
            "file": path.name,
            "activity": activity,
            "group": "",
            "status": "ERROR",
            "error": str(e),
        }


# ─────────────────────────────────────────────────────────────
# Reporting helpers
# ─────────────────────────────────────────────────────────────

def print_summary(rows):
    """Print batch-level summaries."""
    print(
        f"Scanned {len(rows)} trial files\n"
    )

    # ── Status summary
    print("=== Summary by status ===")

    status_counts = Counter()

    for row in rows:
        status = row.get("status", "")
        if status.startswith("FLAG:"):
            status_counts["FLAG"] += 1
        else:
            status_counts[status] += 1

    for status, count in status_counts.most_common():
        print(
            f"  {status:24s}: {count}"
        )

    # ── Class summary
    print("\n=== Summary by class ===")

    by_class = {}

    for row in rows:
        activity = row.get("activity", "")
        by_class.setdefault(activity, []).append(
            row.get("status", "")
        )

    for activity, statuses in sorted(
        by_class.items()
    ):
        clean = 0

        for status in statuses:
            if status in (
                "OK",
                "SKIPPED_STATIC",
            ):
                clean += 1

        print(
            f"  {activity:20s}: "
            f"{clean}/{len(statuses)} clean"
        )

    # ── Detection coverage
    print("\n=== Detection coverage ===")

    non_static = [
        row for row in rows
        if row.get("status") != "SKIPPED_STATIC"
    ]

    detected = [
        row for row in non_static
        if row.get("status") in ("OK",)
        or row.get("status", "").startswith("FLAG:")
    ]

    none_detected = [
        row for row in non_static
        if row.get("status") == "NONE_DETECTED"
    ]

    rejected = [
        row for row in rows
        if row.get("status", "").startswith("REJECTED_")
    ]

    print(
        f"  phase detected:      "
        f"{len(detected)}/{len(non_static)}"
    )
    print(
        f"  none detected:       "
        f"{len(none_detected)}"
    )
    print(
        f"  rejected by quality: "
        f"{len(rejected)}"
    )


def print_flagged_trials(rows):
    """
    Print trials needing visual inspection.

    This includes:
        - NONE_DETECTED
        - FLAG:...
        - quality-gate rejections
        - interpolation failures / malformed trials
    """
    inspectable_flags = []

    for row in rows:
        status = row.get("status", "")

        if status == "OK":
            continue

        if status == "SKIPPED_STATIC":
            continue

        inspectable_flags.append(row)

    print(
        f"\n=== {len(inspectable_flags)} trial(s) worth a closer "
        f"look with inspect_trial.py ==="
    )

    for row in inspectable_flags:
        onset = row.get("onset", "-")
        duration = row.get("duration", "-")

        detail = (
            f"onset={onset} "
            f"duration={duration}"
        )

        print(
            f"  {row.get('file', ''):35s} "
            f"[{row.get('activity', ''):20s}] "
            f"{row.get('status', ''):28s} "
            f"{detail}"
        )

    return inspectable_flags


def print_suggested_commands(rows, data_root):
    """Print inspect_trial.py commands for the first few flagged trials."""
    flagged = [
        row for row in rows
        if row.get("status") not in (
            "OK",
            "SKIPPED_STATIC",
        )
    ]

    if not flagged:
        return

    print("\nSuggested next commands:")

    for row in flagged[:5]:
        activity = row.get("activity", "")
        filename = row.get("file", "")

        print(
            f"  python inspect_trial.py "
            f"--file "
            f"{data_root / activity / filename}"
        )

    if len(flagged) > 5:
        print(
            f"  ... and {len(flagged) - 5} more "
            f"(see saved CSV)"
        )


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description=(
            "Batch phase-detection sanity scan using the "
            "v1 preprocessing path."
        )
    )

    ap.add_argument(
        "--data",
        required=True,
        help=(
            "dataset/ root "
            "(one folder per activity)"
        ),
    )

    ap.add_argument(
        "--out",
        default="phase_detection_report.csv",
        help=(
            "output CSV path "
            "(default: phase_detection_report.csv)"
        ),
    )

    args = ap.parse_args()

    data_root = Path(args.data)
    rows = []

    # ─────────────────────────────────────────────────────────
    # Scan all activity directories
    # ─────────────────────────────────────────────────────────
    for activity_dir in sorted(
        data_root.iterdir()
    ):
        if not activity_dir.is_dir():
            continue

        activity = activity_dir.name

        csvs = sorted(
            activity_dir.glob("*.csv")
        )

        print(
            f"[{activity}] "
            f"{len(csvs)} trial file(s)"
        )

        for csv_path in csvs:
            rows.append(
                scan_trial(
                    csv_path,
                    activity,
                )
            )

    # ─────────────────────────────────────────────────────────
    # Print summaries
    # ─────────────────────────────────────────────────────────
    print()
    print_summary(rows)

    flagged = print_flagged_trials(rows)

    print_suggested_commands(
        flagged,
        data_root,
    )

    # ─────────────────────────────────────────────────────────
    # Save CSV
    # ─────────────────────────────────────────────────────────
    fieldnames = [
        "file",
        "activity",
        "group",
        "actual_duration",
        "real_rate",
        "onset",
        "offset",
        "duration",
        "energy_baseline_mean",
        "energy_baseline_std",
        "energy_threshold",
        "energy_peak",
        "energy_peak_time",
        "energy_above_threshold_pct",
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
        writer.writerows(rows)

    print(
        f"\n[SAVED] {args.out}"
    )


if __name__ == "__main__":
    main()