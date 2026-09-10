#!/usr/bin/env python3
"""
inspect_trial.py — Visual pipeline inspector for one trial
=============================================================
Capstone Fall Detection DTETI UGM 2026 | B-02 | P2

Plots one subcarrier through each preprocessing stage (raw -> interpolated
-> DC-removed -> filtered) so you can visually confirm the pipeline is
doing what it should -- especially that interpolation isn't smoothing away
real transients, and that DC removal / filtering don't distort the fall
signature. Reuses the exact same functions preprocess_pipeline_v1.py runs,
so what you see here is what actually happens in the real pipeline.

Usage:
    python inspect_trial.py --file dataset/fall_forward/csi_fall_forward_001.csv
    python inspect_trial.py --file ... --subcarrier 20 --out inspect.png
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .preprocess_pipeline_v1 import (
    load_trial, interpolate_trial, remove_dc, butterworth_lpf, detect_active_phase,
    CLASS_PHASE_GROUP, PHASE_DETECTION_PARAMS, SC_COLS
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="path to one trial CSV")
    ap.add_argument("--subcarrier", type=int, default=20,
                     help="which sc_XXX index (0-55) to plot (default 20, mid-band)")
    ap.add_argument("--out", default=None, help="output PNG path (default: alongside input file)")
    ap.add_argument("--k-std", type=float, default=None,
                     help="override the detection threshold (std devs above baseline) for this run")
    ap.add_argument("--min-duration", type=float, default=None,
                     help="override the minimum detected-event duration (seconds) for this run")
    ap.add_argument("--sweep", action="store_true",
                     help="print detected span at several k_std candidates instead of plotting one -- "
                          "fast way to compare thresholds against one real trial before committing")
    args = ap.parse_args()

    path = Path(args.file)
    col = SC_COLS[args.subcarrier]
    print(f"Inspecting {path.name}, subcarrier {col}")

    df = load_trial(path)
    t_real = (df["timestamp_us"].values - df["timestamp_us"].values[0]) / 1e6
    raw_sc = df[col].values

    signal, fs, diag = interpolate_trial(df, verbose=True)
    if signal is None:
        print("[ERROR] interpolation failed, cannot inspect")
        return
    t_uniform = np.arange(len(signal)) / fs

    dc_removed = remove_dc(signal, fs)
    filtered = butterworth_lpf(dc_removed, fs)

    if args.sweep:
        print(f"\nSweeping k_std against this trial (min_duration_sec=0.2 fixed):")
        print(f"{'k_std':>6}  {'detected span':>20}  {'duration':>10}")
        for k_std in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0]:
            span = detect_active_phase(filtered, fs, k_std=k_std, min_duration_sec=0.2)
            if span:
                print(f"{k_std:6.1f}  {span[0]:8.2f}s - {span[1]:6.2f}s  {span[1]-span[0]:8.2f}s")
            else:
                print(f"{k_std:6.1f}  {'none detected':>20}")
        print(f"\nCompare each row's span against where you visually see the transient "
              f"in the raw plot (run without --sweep to generate it). Pick the k_std "
              f"whose span most closely brackets the real event -- that's your tuned "
              f"value for this trial's class.")
        return

    detect_kwargs = {}
    if args.k_std is not None:
        detect_kwargs["k_std"] = args.k_std
    if args.min_duration is not None:
        detect_kwargs["min_duration_sec"] = args.min_duration

    if not detect_kwargs:
        # No manual override -- use the SAME per-class-group params the real
        # pipeline uses, inferred from the parent folder name (matches
        # dataset/<activity>/file.csv). Without this, this tool silently
        # tests different logic than what actually generates your dataset.
        activity = path.parent.name
        group = CLASS_PHASE_GROUP.get(activity, "sharp")
        if group is None:
            print(f"Activity '{activity}' -> group=None (e.g. static) -- no detection attempted")
            active_span = None
        else:
            detect_kwargs = PHASE_DETECTION_PARAMS[group]
            detect_kwargs = {key: value for key, value in detect_kwargs.items()
                             if key != "context_sec"}
            print(f"Activity '{activity}' -> group='{group}', params={detect_kwargs}")
            active_span = detect_active_phase(filtered, fs, **detect_kwargs)
    else:
        print(f"Using manual override: {detect_kwargs}")
        active_span = detect_active_phase(filtered, fs, **detect_kwargs)

    print(f"Detected active phase: {active_span}")

    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True)

    axes[0].plot(t_real, raw_sc, 'o', ms=3, color='tab:gray', alpha=0.6, label='real samples')
    axes[0].set_title(f"1. Raw ({col}) -- real captured points only")
    axes[0].legend(loc='upper right')

    axes[1].plot(t_uniform, signal[:, args.subcarrier], '-', lw=1, color='tab:blue',
                 label='interpolated')
    axes[1].plot(t_real, raw_sc, 'o', ms=3, color='tab:gray', alpha=0.6, label='real samples')
    axes[1].set_title(f"2. Interpolated onto uniform grid @ {fs:.1f}Hz -- "
                       f"real points should sit ON the line")
    axes[1].legend(loc='upper right')

    axes[2].plot(t_uniform, dc_removed[:, args.subcarrier], '-', lw=1, color='tab:orange')
    axes[2].axhline(0, color='k', lw=0.5, ls='--')
    axes[2].set_title("3. After DC removal -- should oscillate around 0")

    axes[3].plot(t_uniform, filtered[:, args.subcarrier], '-', lw=1.2, color='tab:red')
    axes[3].axhline(0, color='k', lw=0.5, ls='--')
    axes[3].set_title("4. After Butterworth LPF -- transient shape should survive, "
                       "high-freq noise should smooth out")
    axes[3].set_xlabel("time (s)")

    for ax in axes:
        ax.grid(alpha=0.3)
        if active_span:
            ax.axvspan(active_span[0], active_span[1], color='green', alpha=0.15,
                       label='detected active phase' if ax is axes[0] else None)
    axes[0].legend(loc='upper right')

    fig.suptitle(f"Pipeline inspection: {path.name}", fontsize=13)
    fig.tight_layout()

    out_path = Path(args.out) if args.out else path.with_suffix('.inspect.png')
    fig.savefig(out_path, dpi=120)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()