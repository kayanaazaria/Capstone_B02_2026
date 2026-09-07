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
    load_trial, interpolate_trial, remove_dc, butterworth_lpf,
    detect_active_phase, CLASS_PHASE_GROUP, PHASE_DETECTION_PARAMS,
    EXPECTED_TRIAL_SEC,
)


def scan_trial(path: Path, activity: str) -> dict:
    try:
        df = load_trial(path)
        if len(df) < 10:
            return {"file": path.name, "activity": activity, "status": "TOO_FEW_ROWS"}

        signal, fs, diag = interpolate_trial(df)
        if signal is None:
            return {"file": path.name, "activity": activity, "status": "INTERP_FAILED"}

        dc = remove_dc(signal, fs)
        filtered = butterworth_lpf(dc, fs)

        group = CLASS_PHASE_GROUP.get(activity, "sharp")
        if group is None:
            return {"file": path.name, "activity": activity, "group": "-", "status": "SKIPPED (static)"}

        params = PHASE_DETECTION_PARAMS[group]
        span = detect_active_phase(filtered, fs, **params)

        if span is None:
            return {"file": path.name, "activity": activity, "group": group, "status": "NONE_DETECTED"}

        onset, offset = span
        duration = offset - onset
        flags = []
        if duration < params["min_duration_sec"] * 1.2:
            flags.append("very_short")
        if onset < 0.3 or onset > EXPECTED_TRIAL_SEC * 0.7:
            flags.append("unusual_onset_timing")
        if duration > EXPECTED_TRIAL_SEC * 0.6:
            flags.append("very_long")

        status = ("FLAG:" + ",".join(flags)) if flags else "OK"
        return {"file": path.name, "activity": activity, "group": group,
                "onset": round(onset, 2), "offset": round(offset, 2),
                "duration": round(duration, 2), "status": status}

    except Exception as e:
        return {"file": path.name, "activity": activity, "status": f"ERROR: {e}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset/ root (one folder per activity)")
    ap.add_argument("--out", default="phase_detection_report.csv")
    args = ap.parse_args()

    data_root = Path(args.data)
    rows = []
    for activity_dir in sorted(data_root.iterdir()):
        if not activity_dir.is_dir():
            continue
        activity = activity_dir.name
        for csv_path in sorted(activity_dir.glob("*.csv")):
            rows.append(scan_trial(csv_path, activity))

    print(f"Scanned {len(rows)} trial files\n")

    print("=== Summary by status ===")
    status_counts = Counter(r["status"].split(":")[0] for r in rows)
    for status, count in status_counts.most_common():
        print(f"  {status:20s}: {count}")

    print("\n=== Summary by class ===")
    by_class = {}
    for r in rows:
        by_class.setdefault(r["activity"], []).append(r["status"])
    for activity, statuses in sorted(by_class.items()):
        ok = sum(1 for s in statuses if s == "OK" or s.startswith("SKIPPED"))
        print(f"  {activity:15s}: {ok}/{len(statuses)} clean")

    flagged = [r for r in rows if r["status"] not in ("OK",) and not r["status"].startswith("SKIPPED")]
    print(f"\n=== {len(flagged)} trial(s) worth a closer look with inspect_trial.py ===")
    for r in flagged:
        detail = f"onset={r.get('onset','-')} duration={r.get('duration','-')}"
        print(f"  {r['file']:35s} [{r['activity']:15s}] {r['status']:30s} {detail}")

    if flagged:
        print("\nSuggested next commands:")
        for r in flagged[:5]:
            print(f"  python inspect_trial.py --file {args.data}/{r['activity']}/{r['file']}")
        if len(flagged) > 5:
            print(f"  ... and {len(flagged)-5} more (see saved CSV)")

    with open(args.out, "w", newline="") as f:
        fieldnames = ["file", "activity", "group", "onset", "offset", "duration", "status"]
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\n[SAVED] {args.out}")


if __name__ == "__main__":
    main()
