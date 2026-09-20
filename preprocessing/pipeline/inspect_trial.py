#!/usr/bin/env python3
"""
inspect_trial.py — Visual pipeline inspector for one trial
=============================================================
Capstone Fall Detection DTETI UGM 2026 | B-02 | P2

Visually inspects one CSI trial through the preprocessing stages used by
preprocess_pipeline_v1.py:

    load
    -> interpolate onto uniform time grid
    -> quality gate
    -> DC removal
    -> Butterworth LPF
    -> sliding-window generation
    -> resample each window to TARGET_SAMPLES

The current v1 pipeline does NOT perform active-phase detection or
event-based window selection. Every complete sliding window from a valid
filtered trial is retained.

This inspector intentionally stops before PCA and StandardScaler because
those transforms are fitted across the complete dataset, not independently
on a single trial.

Usage:
    python inspect_trial.py \
        --file dataset/fall_forward/csi_fall_forward_001.csv

    python inspect_trial.py \
        --file dataset/fall_forward/csi_fall_forward_001.csv \
        --subcarrier 20 \
        --out inspect.png
"""

import argparse
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# If inspect_trial.py and preprocess_pipeline_v1.py are in the same folder,
# use this import.
from .preprocess_pipeline_v1 import (
    load_trial,
    interpolate_trial,
    remove_dc,
    butterworth_lpf,
    make_windows,
    SC_COLS,
    EXPECTED_TRIAL_SEC,
    WINDOW_SEC,
    STRIDE_SEC,
    TARGET_SAMPLES,
)


# ─────────────────────────────────────────────────────────────
# Quality gate
# ─────────────────────────────────────────────────────────────
def check_quality_gate(diag, fs):
    """
    Reproduce the quality-gate logic from preprocess_pipeline_v1.py.

    Current pipeline rejects a trial when:
        1. interpolated duration > EXPECTED_TRIAL_SEC * 1.5
        2. real sample rate < 30 Hz

    Returns:
        dict containing duration, real sample rate, and pass/fail status.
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

    duration_ok = (
        actual_duration <= duration_limit
    )

    sample_rate_ok = (
        real_rate >= 30.0
    )

    return {
        "actual_duration": actual_duration,
        "real_rate": real_rate,
        "duration_limit": duration_limit,
        "duration_ok": duration_ok,
        "sample_rate_ok": sample_rate_ok,
        "passed": (
            duration_ok
            and sample_rate_ok
        ),
    }


def print_quality_gate(quality):
    """Print quality-gate information."""

    print("\nQuality gate:")

    print(
        f"  duration: {quality['actual_duration']:.2f}s "
        f"(limit {quality['duration_limit']:.2f}s) "
        f"{'PASS' if quality['duration_ok'] else 'FAIL'}"
    )

    print(
        f"  real sample rate: {quality['real_rate']:.1f} Hz "
        f"(minimum 30.0 Hz) "
        f"{'PASS' if quality['sample_rate_ok'] else 'FAIL'}"
    )

    print(
        f"  overall quality gate: "
        f"{'PASS' if quality['passed'] else 'FAIL'}"
    )


# ─────────────────────────────────────────────────────────────
# Window inspection
# ─────────────────────────────────────────────────────────────
def build_window_info(
    signal,
    fs,
    window_sec=WINDOW_SEC,
    stride_sec=STRIDE_SEC,
    target_samples=TARGET_SAMPLES,
):
    """
    Reproduce the sliding-window timing used by make_windows().

    Current v1 behavior:
        - no active-phase detection
        - no event-overlap requirement
        - every complete sliding window is retained
        - every retained window is resampled to target_samples

    Returns:
        list of dictionaries describing each generated window.
    """

    win_len = int(
        window_sec * fs
    )

    stride_len = int(
        stride_sec * fs
    )

    if (
        win_len < 2
        or len(signal) < win_len
        or stride_len < 1
    ):
        return []

    info = []

    for start in range(
        0,
        len(signal) - win_len + 1,
        stride_len,
    ):
        end = start + win_len

        info.append({
            "start_idx": start,
            "end_idx": end,
            "start_sec": start / fs,
            "end_sec": end / fs,
            "input_samples": win_len,
            "output_samples": target_samples,
        })

    return info


def print_window_summary(window_info):
    """Print sliding-window summary."""

    print("\nWindowing:")

    print(
        f"  window size: {WINDOW_SEC:.2f}s"
    )

    print(
        f"  stride:      {STRIDE_SEC:.2f}s"
    )

    print(
        f"  target samples per window: "
        f"{TARGET_SAMPLES}"
    )

    if not window_info:
        print(
            "  no valid complete windows"
        )
        return

    print(
        f"  windows produced: "
        f"{len(window_info)}"
    )

    print(
        "  window selection: "
        "ALL complete sliding windows retained"
    )

    print("\n  Windows:")

    print(
        f"  {'#':>3}  "
        f"{'start':>8}  "
        f"{'end':>8}  "
        f"{'input':>8}  "
        f"{'output':>8}"
    )

    for i, item in enumerate(
        window_info
    ):
        print(
            f"  {i:>3}  "
            f"{item['start_sec']:>7.2f}s  "
            f"{item['end_sec']:>7.2f}s  "
            f"{item['input_samples']:>8}  "
            f"{item['output_samples']:>8}"
        )


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(
        description=(
            "Visually inspect preprocess_pipeline_v1 "
            "on one CSI trial."
        )
    )

    ap.add_argument(
        "--file",
        required=True,
        help="path to one trial CSV",
    )

    ap.add_argument(
        "--subcarrier",
        type=int,
        default=20,
        help=(
            "which sc_XXX index (0-55) to plot "
            "(default: 20)"
        ),
    )

    ap.add_argument(
        "--out",
        default=None,
        help=(
            "output PNG path "
            "(default: alongside input file)"
        ),
    )

    args = ap.parse_args()

    if not (
        0 <= args.subcarrier < len(SC_COLS)
    ):
        raise ValueError(
            f"--subcarrier must be between "
            f"0 and {len(SC_COLS) - 1}"
        )

    path = Path(
        args.file
    )

    col = SC_COLS[
        args.subcarrier
    ]

    print(
        f"Inspecting {path.name}, "
        f"subcarrier {col}"
    )

    # ─────────────────────────────────────────────────────────
    # Step 1: Load
    # ─────────────────────────────────────────────────────────
    df = load_trial(
        path
    )

    if len(df) < 10:
        print(
            f"[ERROR] too few valid rows "
            f"after loading: {len(df)}"
        )
        return

    print(
        f"  load: {len(df)} valid rows"
    )

    # Real timestamp axis
    t_real = (
        df["timestamp_us"].values
        - df["timestamp_us"].values[0]
    ) / 1e6

    raw_sc = df[
        col
    ].values

    # ─────────────────────────────────────────────────────────
    # Step 2: Interpolation
    # ─────────────────────────────────────────────────────────
    signal, fs, diag = interpolate_trial(
        df,
        verbose=True,
    )

    if signal is None:
        print(
            "[ERROR] interpolation failed, "
            "cannot inspect"
        )
        return

    t_uniform = (
        np.arange(len(signal))
        / fs
    )

    # ─────────────────────────────────────────────────────────
    # Step 3: Quality gate
    # ─────────────────────────────────────────────────────────
    quality = check_quality_gate(
        diag,
        fs,
    )

    print_quality_gate(
        quality
    )

    if not quality["passed"]:
        print(
            "\n[NOTE] The production v1 pipeline "
            "would reject this trial here."
        )

        print(
            "[NOTE] Remaining processing is shown "
            "for diagnostic inspection only; "
            "these windows would NOT enter the "
            "processed dataset."
        )

    # ─────────────────────────────────────────────────────────
    # Step 4: DC removal
    # ─────────────────────────────────────────────────────────
    dc_removed = remove_dc(
        signal,
        fs,
    )

    post_mean = np.abs(
        dc_removed.mean(axis=0)
    ).max()

    print(
        f"\n  DC removal: "
        f"max residual mean = "
        f"{post_mean:.4f}"
    )

    # ─────────────────────────────────────────────────────────
    # Step 5: Butterworth LPF
    # ─────────────────────────────────────────────────────────
    pre_energy_total = np.sum(
        dc_removed ** 2
    )

    filtered = butterworth_lpf(
        dc_removed,
        fs,
    )

    post_energy_total = np.sum(
        filtered ** 2
    )

    retained_pct = (
        100.0
        * post_energy_total
        / max(
            pre_energy_total,
            1e-9,
        )
    )

    print(
        f"  filter: energy "
        f"{pre_energy_total:.0f} -> "
        f"{post_energy_total:.0f} "
        f"({retained_pct:.1f}% retained)"
    )

    if (
        post_energy_total
        > pre_energy_total * 1.5
    ):
        print(
            "[WARN] filter increased total "
            "signal energy -- check cutoff/fs"
        )

    # ─────────────────────────────────────────────────────────
    # Step 6: Windowing
    # ─────────────────────────────────────────────────────────
    window_info = build_window_info(
        filtered,
        fs,
    )

    print_window_summary(
        window_info
    )

    # Run the REAL pipeline function as well.
    actual_windows, kept_count, dropped_count = (
        make_windows(
            filtered,
            fs,
        )
    )

    print(
        f"\n  make_windows() result: "
        f"{len(actual_windows)} window(s), "
        f"{kept_count} kept, "
        f"{dropped_count} dropped"
    )

    # ── Cross-check inspector vs actual pipeline
    if (
        len(actual_windows)
        != len(window_info)
    ):
        print(
            "[WARN] Inspector window count does "
            "not match make_windows()!"
        )

        print(
            f"       inspector: "
            f"{len(window_info)}"
        )

        print(
            f"       pipeline:  "
            f"{len(actual_windows)}"
        )

    else:
        print(
            "[OK] inspector window count matches "
            "make_windows()"
        )

    # Current pipeline should never deliberately
    # drop a complete candidate window.
    if dropped_count != 0:
        print(
            "[WARN] Current v1 is expected to "
            "drop 0 candidate windows, but "
            f"make_windows() reported "
            f"{dropped_count}."
        )

    if actual_windows:
        unique_shapes = sorted(
            set(
                window.shape
                for window
                in actual_windows
            )
        )

        print(
            f"  output window shape(s): "
            f"{unique_shapes}"
        )

        expected_shape = (
            TARGET_SAMPLES,
            filtered.shape[1],
        )

        if all(
            window.shape
            == expected_shape
            for window
            in actual_windows
        ):
            print(
                f"  [OK] all window shapes are "
                f"{expected_shape}"
            )

        else:
            print(
                "[WARN] unexpected window "
                "shape detected"
            )

    # ─────────────────────────────────────────────────────────
    # Plot
    # ─────────────────────────────────────────────────────────
    fig, axes = plt.subplots(
        6,
        1,
        figsize=(12, 15),
        sharex=True,
    )

    # ── Plot 1: Raw
    axes[0].plot(
        t_real,
        raw_sc,
        "o",
        ms=3,
        alpha=0.6,
        label="real samples",
    )

    axes[0].set_title(
        f"1. Raw ({col}) — "
        f"real captured samples"
    )

    axes[0].set_ylabel(
        "Amplitude"
    )

    axes[0].legend(
        loc="upper right"
    )

    # ── Plot 2: Interpolated
    axes[1].plot(
        t_uniform,
        signal[
            :,
            args.subcarrier,
        ],
        "-",
        lw=1,
        label="uniform-grid signal",
    )

    axes[1].plot(
        t_real,
        raw_sc,
        "o",
        ms=3,
        alpha=0.5,
        label="original samples",
    )

    axes[1].set_title(
        f"2. Interpolated onto uniform grid "
        f"@ {fs:.1f} Hz — "
        f"original samples shown for comparison"
    )

    axes[1].set_ylabel(
        "Amplitude"
    )

    axes[1].legend(
        loc="upper right"
    )

    # ── Plot 3: DC removed
    axes[2].plot(
        t_uniform,
        dc_removed[
            :,
            args.subcarrier,
        ],
        "-",
        lw=1,
    )

    axes[2].axhline(
        0,
        lw=0.5,
        ls="--",
    )

    axes[2].set_title(
        "3. After causal EMA DC removal"
    )

    axes[2].set_ylabel(
        "Amplitude"
    )

    # ── Plot 4: Butterworth filtered
    axes[3].plot(
        t_uniform,
        filtered[
            :,
            args.subcarrier,
        ],
        "-",
        lw=1.2,
    )

    axes[3].axhline(
        0,
        lw=0.5,
        ls="--",
    )

    axes[3].set_title(
        "4. After causal Butterworth LPF"
    )

    axes[3].set_ylabel(
        "Amplitude"
    )

    # ── Plot 5: DC-removed vs filtered
    axes[4].plot(
        t_uniform,
        dc_removed[
            :,
            args.subcarrier,
        ],
        lw=0.9,
        alpha=0.6,
        label="before LPF",
    )

    axes[4].plot(
        t_uniform,
        filtered[
            :,
            args.subcarrier,
        ],
        lw=1.2,
        label="after LPF",
    )

    axes[4].set_title(
        "5. Filter comparison — "
        "movement structure should remain while "
        "high-frequency variation is reduced"
    )

    axes[4].set_ylabel(
        "Amplitude"
    )

    axes[4].legend(
        loc="upper right"
    )

    # ── Plot 6: Sliding windows
    axes[5].plot(
        t_uniform,
        filtered[
            :,
            args.subcarrier,
        ],
        lw=1.0,
        alpha=0.8,
        label=f"{col} filtered",
    )

    for i, item in enumerate(
        window_info
    ):
        axes[5].axvspan(
            item["start_sec"],
            item["end_sec"],
            alpha=0.10,
        )

        midpoint = (
            item["start_sec"]
            + item["end_sec"]
        ) / 2.0

        axes[5].text(
            midpoint,
            0.96,
            f"W{i}",
            transform=(
                axes[5]
                .get_xaxis_transform()
            ),
            ha="center",
            va="top",
            fontsize=8,
        )

        # Mark the start of each window
        axes[5].axvline(
            item["start_sec"],
            lw=0.5,
            ls=":",
            alpha=0.6,
        )

    axes[5].set_title(
        f"6. All sliding windows retained — "
        f"{WINDOW_SEC:.2f}s window / "
        f"{STRIDE_SEC:.2f}s stride / "
        f"{TARGET_SAMPLES} samples after resampling"
    )

    axes[5].set_ylabel(
        "Amplitude"
    )

    axes[5].set_xlabel(
        "Time (s)"
    )

    axes[5].legend(
        loc="upper right"
    )

    # ─────────────────────────────────────────────────────────
    # Common plot formatting
    # ─────────────────────────────────────────────────────────
    gate_status = (
        "PASS"
        if quality["passed"]
        else (
            "FAIL — production pipeline "
            "would reject this trial"
        )
    )

    fig.suptitle(
        f"Pipeline inspection: "
        f"{path.name}\n"
        f"quality gate: {gate_status} | "
        f"fs: {fs:.1f} Hz | "
        f"windows: {len(actual_windows)}",
        fontsize=13,
    )

    for ax in axes:
        ax.grid(
            alpha=0.3
        )

    fig.tight_layout(
        rect=(
            0,
            0,
            1,
            0.96,
        )
    )

    # ─────────────────────────────────────────────────────────
    # Save
    # ─────────────────────────────────────────────────────────
    out_path = (
        Path(args.out)
        if args.out
        else path.with_suffix(
            ".inspect.png"
        )
    )

    fig.savefig(
        out_path,
        dpi=120,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    print(
        f"\n[SAVED] {out_path}"
    )

    # Final reminder about dataset inclusion
    if not quality["passed"]:
        print(
            "\n[IMPORTANT] This visualization continued "
            "past the failed quality gate only for diagnosis."
        )

        print(
            "            preprocess_pipeline_v1.py would "
            "NOT save any windows from this trial."
        )


if __name__ == "__main__":
    main()