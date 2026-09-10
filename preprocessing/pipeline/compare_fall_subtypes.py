#!/usr/bin/env python3
"""
compare_fall_subtypes.py — batch diagnostic for fall_sideways vs other fall_* classes
=======================================================================================
Capstone Fall Detection DTETI UGM 2026 | B-02 | P2

Runs every trial in the given fall_* subclass folders through the same
load -> interpolate -> DC removal -> Butterworth LPF stages the real
pipeline uses, then reports per-trial diagnostics for detect_active_phase's
threshold test -- not just the final (onset, offset) span, but WHY it
landed where it did:

  - threshold        the trial's own baseline_mean + k_std*baseline_std
  - peak_energy       highest energy sample anywhere in the trial
  - peak_ratio        peak_energy / threshold
                        >1  -> something in the trial DID cross the bar
                        <=1 -> NOTHING in the trial ever crossed it
  - longest_run_sec   longest contiguous stretch above threshold, BEFORE
                       min/max-duration filtering -- tells you whether an
                       event was detected-but-discarded for being too
                       short, vs never detected at all
  - final_span        what detect_active_phase actually returns after all
                       filters (None if nothing survived)

Use this to tell apart two different explanations for one fall subtype
recalling worse than its siblings:

  (a) preprocessing/threshold problem: peak_ratio is comfortably >1
      and/or longest_run_sec is close to but just under min_duration_sec
      -- a real event IS there, current params are just discarding it.
      Fix: give this subtype (or the "sharp" group generally) different
      k_std / min_duration_sec / context_sec in PHASE_DETECTION_PARAMS.

  (b) physical/RF limitation: peak_ratio hovers at or below 1 across most
      trials of this subtype -- the motion itself doesn't disturb the CSI
      signal as much given your current two-node placement. No amount of
      threshold tuning fixes this; it's a node-placement / Fresnel-zone
      geometry issue worth flagging to the team, not a preprocessing bug.

Usage:
    python compare_fall_subtypes.py --data ./dataset \\
        --classes fall_forward fall_backward fall_sideways fall_sitting

NOTE ON IMPORTS: this assumes preprocess_pipeline_v1.py (or your v2 with
the context-padding fix) is importable as a plain module in the same
directory, matching how you run preprocess_pipeline_v1.py itself. Adjust
the import below to a relative import (`from .preprocess_pipeline_v1
import ...`) if your project runs these as a package, as inspect_trial.py
does.
"""
import argparse
from pathlib import Path

import numpy as np

from .preprocess_pipeline_v1 import (
    load_trial, interpolate_trial, remove_dc, butterworth_lpf,
    CLASS_PHASE_GROUP, PHASE_DETECTION_PARAMS,
)


def diagnose_active_phase(signal, fs, baseline_sec=1.0, k_std=4.0,
                           min_duration_sec=0.2, max_duration_sec=None,
                           smooth_sec=0.0):
    """Same math as detect_active_phase() -- including its optional energy
    smoothing -- but returns the intermediate numbers instead of just the
    final span, so you can see WHY a trial did or didn't produce a
    detected event -- not just that it did or didn't."""
    energy = np.sum(signal ** 2, axis=1)
    n_baseline = max(1, int(baseline_sec * fs))
    baseline = energy[:n_baseline]
    baseline_mean = float(baseline.mean())
    baseline_std = float(baseline.std())
    threshold = baseline_mean + k_std * baseline_std

    if smooth_sec and smooth_sec > 0:
        smooth_win = max(1, int(round(smooth_sec * fs)))
        if smooth_win > 1:
            kernel = np.ones(smooth_win) / smooth_win
            energy = np.convolve(energy, kernel, mode="same")

    peak_energy = float(energy.max())
    peak_ratio = peak_energy / threshold if threshold > 0 else float("inf")

    active_mask = energy > threshold
    longest_run_sec = 0.0
    final_span = None
    if active_mask.any():
        diffs = np.diff(np.concatenate(([0], active_mask.astype(int), [0])))
        starts = np.where(diffs == 1)[0]
        ends = np.where(diffs == -1)[0]
        durations = (ends - starts) / fs
        if len(durations):
            longest_run_sec = float(durations.max())

        eligible = durations >= min_duration_sec
        if max_duration_sec is not None:
            eligible &= durations <= max_duration_sec
        if eligible.any():
            eligible_indices = np.flatnonzero(eligible)
            best = eligible_indices[np.argmax(durations[eligible])]
            final_span = (float(starts[best] / fs), float(ends[best] / fs))

    return {
        "baseline_mean": baseline_mean, "baseline_std": baseline_std,
        "threshold": threshold, "peak_energy": peak_energy,
        "peak_ratio": peak_ratio, "longest_run_sec": longest_run_sec,
        "final_span": final_span,
    }


def process_one(csv_path):
    df = load_trial(csv_path)
    if len(df) < 10:
        return None
    signal, fs, diag = interpolate_trial(df)
    if signal is None:
        return None
    signal = remove_dc(signal, fs)
    signal = butterworth_lpf(signal, fs)
    return signal, fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset/ root (one folder per activity)")
    ap.add_argument("--classes", nargs="+",
                     default=["fall_forward", "fall_backward", "fall_sideways", "fall_sitting"],
                     help="which fall_* subclasses to compare (folder names under --data)")
    ap.add_argument("--reduced-k-std", nargs="+", type=float,
                     default=None,
                     help="sweep k_std values for the sharp_weak group")
    args = ap.parse_args()

    data_root = Path(args.data)
    summary = []
    k_candidates = args.reduced_k_std or [None]

    for candidate in k_candidates:
        if candidate is not None:
            print(f"\n######## sharp_weak k_std={candidate:.1f} ########")

        for cls in args.classes:
            cls_dir = data_root / cls
            if not cls_dir.is_dir():
                print(f"[SKIP] {cls}: no folder at {cls_dir}")
                continue
            group = CLASS_PHASE_GROUP.get(cls, "sharp")
            params = dict(PHASE_DETECTION_PARAMS.get(group, {}))
            params.pop("context_sec", None)  # not a detect_active_phase arg
            if candidate is not None and group == "sharp_weak":
                params["k_std"] = candidate
        
            csvs = sorted(cls_dir.glob("*.csv"))
            print(f"\n=== {cls} (group={group}, params={params}) -- {len(csvs)} trials ===")
            print(f"{'file':<32} {'peak_ratio':>10} {'longest_run':>12} {'final_span':>18}")

            n_none = 0
            peak_ratios = []
            for csv_path in csvs:
                result = process_one(csv_path)
                if result is None:
                    print(f"{csv_path.name:<32} [skipped -- too few valid rows or interp failed]")
                    continue
                signal, fs = result
                d = diagnose_active_phase(signal, fs, **params)
                peak_ratios.append(d["peak_ratio"])
                if d["final_span"] is None:
                    n_none += 1
                span_str = (f"{d['final_span'][0]:.2f}-{d['final_span'][1]:.2f}s"
                            if d["final_span"] else "NONE")
                print(f"{csv_path.name:<32} {d['peak_ratio']:>10.2f} "
                      f"{d['longest_run_sec']:>11.2f}s {span_str:>18}")

            if peak_ratios:
                pct_none = 100 * n_none / len(peak_ratios)
                print(f"  -> {n_none}/{len(peak_ratios)} trials ({pct_none:.0f}%) produced NO "
                      f"detected span")
                print(f"  -> peak_ratio: mean={np.mean(peak_ratios):.2f}, "
                      f"median={np.median(peak_ratios):.2f}, min={np.min(peak_ratios):.2f}, "
                      f"max={np.max(peak_ratios):.2f}")
                summary.append((candidate, cls, pct_none, float(np.median(peak_ratios))))

    if len(summary) > 1:
        print("\n=== Summary across classes ===")
        print(f"{'candidate':<10} {'class':<20} {'% no-span':>10} {'median peak_ratio':>20}")
        for candidate, cls, pct_none, med_ratio in summary:
            flag = ""
            if med_ratio <= 1.2:
                flag = "  <- near/below threshold: check node placement / RF geometry"
            elif pct_none > 20:
                flag = "  <- many discarded despite clearing threshold: check duration/k_std"
            candidate_label = "default" if candidate is None else f"k={candidate:.1f}"
            print(f"{candidate_label:<10} {cls:<20} {pct_none:>9.0f}% {med_ratio:>20.2f}{flag}")


if __name__ == "__main__":
    main()