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
    python inspect_trial.py --file datasets/fall_forward/csi_fall_forward_001.csv
    python inspect_trial.py --file ... --subcarrier 20 --out inspect.png
    PAKE INI DARI ROOT:
    python -m preprocessing.pipeline.inspect_trial --file datasets/fall_forward/csi_fall_forward_001_003237.csv
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from preprocessing.pipeline.preprocess_pipeline_v1 import (
    load_trial, interpolate_trial, remove_dc, butterworth_lpf, SC_COLS
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True, help="path to one trial CSV")
    ap.add_argument("--subcarrier", type=int, default=20,
                     help="which sc_XXX index (0-55) to plot (default 20, mid-band)")
    ap.add_argument("--out", default=None, help="output PNG path (default: alongside input file)")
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

    dc_removed = remove_dc(signal)
    filtered = butterworth_lpf(dc_removed, fs)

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

    fig.suptitle(f"Pipeline inspection: {path.name}", fontsize=13)
    fig.tight_layout()

    out_path = Path(args.out) if args.out else path.with_suffix('.inspect.png')
    fig.savefig(out_path, dpi=120)
    print(f"[SAVED] {out_path}")


if __name__ == "__main__":
    main()
