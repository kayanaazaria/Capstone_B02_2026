"""Summarize a continuous replay against manually marked fall intervals."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True,
                        help="CSV: event_type,start_sec,end_sec; mark falls as event_type=fall")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--cooldown-sec", type=float, default=4.0)
    parser.add_argument("--detection-delay-sec", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.events.open(newline="", encoding="utf-8-sig") as handle:
        events = list(csv.DictReader(handle))
    falls = sorted((float(row["start_sec"]), float(row["end_sec"]))
                   for row in events if row["event_type"].strip().lower() == "fall")
    if any(end < start for start, end in falls):
        raise ValueError("An event ends before it starts")
    with args.predictions.open(newline="", encoding="utf-8-sig") as handle:
        windows = list(csv.DictReader(handle))
    if not windows:
        raise ValueError("No prediction windows to score")
    end_time = max(float(row["end_sec"]) for row in windows)
    if any(end > end_time for _, end in falls):
        raise ValueError("Fall annotation extends beyond the prediction recording")
    # Alarm candidates are reconstructed from probabilities so the same file
    # can be scored even when live alarm output was deliberately disabled.
    candidates = []
    last_alarm = -float("inf")
    blocked = 0
    for row in windows:
        if row["quality"] != "ok":
            blocked += 1
            continue
        probability = float(row["probability"])
        t = float(row["end_sec"])
        if probability >= args.threshold and t - last_alarm >= args.cooldown_sec:
            candidates.append(t)
            last_alarm = t
    detections = []
    for start, end in falls:
        hits = [t for t in candidates if start <= t <= end + args.detection_delay_sec]
        detections.append({"start_sec": start, "end_sec": end,
                           "detected": bool(hits),
                           "first_alarm_sec": min(hits) if hits else None,
                           "delay_sec": min(hits) - start if hits else None})
    false_alarms = [t for t in candidates if not any(start <= t <= end + args.detection_delay_sec
                                                     for start, end in falls)]

    # Window-level accuracy. Every quality-passed window that produced a
    # probability is one classified example: prediction = probability >=
    # threshold, ground truth = the window overlaps a marked fall interval.
    # Falls are rare, so plain accuracy is dominated by non-fall windows;
    # precision / recall / f1 for the fall class are reported alongside it.
    def overlaps_fall(w_start: float, w_end: float) -> bool:
        return any(w_start < f_end and f_start < w_end for f_start, f_end in falls)

    tp = fp = tn = fn = 0
    for row in windows:
        if row["quality"] != "ok" or not row["probability"]:
            continue
        predicted_fall = float(row["probability"]) >= args.threshold
        actual_fall = overlaps_fall(float(row["start_sec"]), float(row["end_sec"]))
        if predicted_fall and actual_fall:
            tp += 1
        elif predicted_fall and not actual_fall:
            fp += 1
        elif not predicted_fall and actual_fall:
            fn += 1
        else:
            tn += 1
    scored_windows = tp + fp + tn + fn
    accuracy = (tp + tn) / scored_windows if scored_windows else None
    precision = tp / (tp + fp) if (tp + fp) else None
    window_recall = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * precision * window_recall / (precision + window_recall)
          if precision and window_recall else None)

    def union(intervals):
        merged = []
        for start, end in sorted(intervals):
            if merged and start <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        return merged

    # Use only quality-passed observation time in the denominator. A long
    # dropout must not make the false-alarm rate look artificially low.
    coverage = union((float(row["start_sec"]), float(row["end_sec"]))
                     for row in windows if row["quality"] == "ok")
    merged = union(falls)
    covered_sec = sum(end - start for start, end in coverage)
    fall_covered_sec = sum(max(0, min(c_end, f_end) - max(c_start, f_start))
                           for c_start, c_end in coverage for f_start, f_end in merged)
    nonfall_hours = max(0, covered_sec - fall_covered_sec) / 3600
    report = {"threshold": args.threshold, "cooldown_sec": args.cooldown_sec,
              "detection_delay_sec": args.detection_delay_sec,
              "duration_sec": end_time, "quality_passed_coverage_sec": covered_sec,
              "quality_blocked_windows": blocked,
              "fall_events": len(falls), "detected_fall_events": sum(d["detected"] for d in detections),
              "event_recall": sum(d["detected"] for d in detections) / len(falls) if falls else None,
              "false_alarms": len(false_alarms), "false_alarm_times_sec": false_alarms,
              "nonfall_hours": nonfall_hours,
              "false_alarms_per_nonfall_hour": len(false_alarms) / nonfall_hours if nonfall_hours else None,
              "window_accuracy": accuracy,
              "window_precision": precision,
              "window_recall": window_recall,
              "window_f1": f1,
              "scored_windows": scored_windows,
              "window_confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
              "detections": detections}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("fall_events", "detected_fall_events",
                                              "false_alarms", "false_alarms_per_nonfall_hour",
                                              "window_accuracy", "window_precision",
                                              "window_recall", "window_f1")}, indent=2))


if __name__ == "__main__":
    main()
