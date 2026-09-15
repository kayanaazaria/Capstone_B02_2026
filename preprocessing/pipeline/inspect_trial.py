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
    load_trial,
    interpolate_trial,
    remove_dc,
    butterworth_lpf,
    detect_active_phase,
    make_windows,
    CLASS_PHASE_GROUP,
    PHASE_DETECTION_PARAMS,
    SC_COLS,
    EXPECTED_TRIAL_SEC,
    WINDOW_SEC,
    STRIDE_SEC,
    TARGET_SAMPLES,
)


def check_quality_gate(diag, fs):
    """
    Reproduce the quality-gate logic from preprocess_pipeline_v1.py.

    Returns:
        dict with duration, real sample rate, and pass/fail information.
    """
    actual_duration = diag["n_interp_samples"] / fs if fs > 0 else 0.0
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


def compute_detection_energy(signal):
    """
    Compute exactly the aggregate energy used by detect_active_phase():

        energy = np.sum(signal ** 2, axis=1)

    signal shape: [T, 56]
    returns: [T]
    """
    return np.sum(signal ** 2, axis=1)


def build_window_info(
    signal,
    fs,
    active_span,
    window_sec=WINDOW_SEC,
    stride_sec=STRIDE_SEC,
    target_samples=TARGET_SAMPLES,
    overlap_threshold=0.5,
):
    """
    Reproduce the candidate-window timing logic used by make_windows() while
    also retaining information useful for visualization.

    Returns a list of dictionaries, one per candidate window.
    """
    win_len = int(window_sec * fs)
    stride_len = int(stride_sec * fs)

    if win_len < 2 or len(signal) < win_len or stride_len < 1:
        return []

    info = []

    for start in range(0, len(signal) - win_len + 1, stride_len):
        win_start_sec = start / fs
        win_end_sec = (start + win_len) / fs

        if active_span is None:
            overlap_frac = 1.0
        else:
            a0, a1 = active_span
            active_duration = a1 - a0

            if active_duration <= 0:
                overlap_frac = 1.0
            else:
                overlap = max(
                    0.0,
                    min(win_end_sec, a1) - max(win_start_sec, a0),
                )
                overlap_frac = overlap / active_duration

        kept = overlap_frac >= overlap_threshold

        info.append({
            "start_idx": start,
            "end_idx": start + win_len,
            "start_sec": win_start_sec,
            "end_sec": win_end_sec,
            "overlap_frac": overlap_frac,
            "kept": kept,
        })

    return info


def print_quality_gate(quality):
    """Print quality-gate information in a compact form."""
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


def print_window_summary(window_info):
    """Print candidate/kept window summary."""
    if not window_info:
        print("\nWindowing:")
        print("  no valid candidate windows")
        return

    kept = sum(item["kept"] for item in window_info)
    dropped = len(window_info) - kept

    print("\nWindowing:")
    print(f"  window size: {WINDOW_SEC:.2f}s")
    print(f"  stride:      {STRIDE_SEC:.2f}s")
    print(f"  target samples per window: {TARGET_SAMPLES}")
    print(f"  candidate windows: {len(window_info)}")
    print(f"  kept windows:      {kept}")
    print(f"  dropped windows:   {dropped}")

    print("\n  Candidate windows:")
    print(
        f"  {'#':>3}  {'start':>8}  {'end':>8}  "
        f"{'overlap':>10}  {'status':>8}"
    )

    for i, item in enumerate(window_info):
        print(
            f"  {i:>3}  "
            f"{item['start_sec']:>7.2f}s  "
            f"{item['end_sec']:>7.2f}s  "
            f"{100.0 * item['overlap_frac']:>9.1f}%  "
            f"{'KEEP' if item['kept'] else 'DROP':>8}"
        )


def main():
    ap = argparse.ArgumentParser(
        description=(
            "Visually inspect preprocess_pipeline_v1 on one CSI trial."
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
        help="which sc_XXX index (0-55) to plot (default 20)",
    )

    ap.add_argument(
        "--out",
        default=None,
        help="output PNG path "
             "(default: alongside input file)",
    )

    ap.add_argument(
        "--k-std",
        type=float,
        default=None,
        help=(
            "override active-phase detection threshold "
            "(standard deviations above baseline)"
        ),
    )

    ap.add_argument(
        "--min-duration",
        type=float,
        default=None,
        help="override minimum detected-event duration in seconds",
    )

    ap.add_argument(
        "--max-duration",
        type=float,
        default=None,
        help="override maximum detected-event duration in seconds",
    )

    ap.add_argument(
        "--baseline-sec",
        type=float,
        default=None,
        help="override baseline duration used by active-phase detection",
    )

    ap.add_argument(
        "--sweep",
        action="store_true",
        help=(
            "print detected span at several k_std candidates instead of "
            "plotting one run; exploratory threshold check only"
        ),
    )

    args = ap.parse_args()

    if not 0 <= args.subcarrier < len(SC_COLS):
        raise ValueError(
            f"--subcarrier must be between 0 and {len(SC_COLS) - 1}"
        )

    path = Path(args.file)
    col = SC_COLS[args.subcarrier]

    print(f"Inspecting {path.name}, subcarrier {col}")

    # ─────────────────────────────────────────────────────────
    # Step 1: Load
    # ─────────────────────────────────────────────────────────
    df = load_trial(path)

    if len(df) < 10:
        print(
            f"[ERROR] too few valid rows after loading: {len(df)}"
        )
        return

    print(f"  load: {len(df)} valid rows")

    # Real-time axis for raw samples
    t_real = (
        df["timestamp_us"].values
        - df["timestamp_us"].values[0]
    ) / 1e6

    raw_sc = df[col].values

    # ─────────────────────────────────────────────────────────
    # Step 2: Interpolation
    # ─────────────────────────────────────────────────────────
    signal, fs, diag = interpolate_trial(
        df,
        verbose=True,
    )

    if signal is None:
        print(
            "[ERROR] interpolation failed, cannot inspect"
        )
        return

    t_uniform = np.arange(len(signal)) / fs

    # ─────────────────────────────────────────────────────────
    # Step 3: Quality gate
    # ─────────────────────────────────────────────────────────
    quality = check_quality_gate(diag, fs)
    print_quality_gate(quality)

    if not quality["passed"]:
        print(
            "\n[NOTE] The real v1 pipeline would reject this trial "
            "at the quality-gate stage."
        )

    # ─────────────────────────────────────────────────────────
    # Step 4: DC removal
    # ─────────────────────────────────────────────────────────
    dc_removed = remove_dc(signal, fs)

    post_mean = np.abs(dc_removed.mean(axis=0)).max()

    print(
        f"  DC removal: max residual mean = "
        f"{post_mean:.4f}"
    )

    # ─────────────────────────────────────────────────────────
    # Step 5: Butterworth LPF
    # ─────────────────────────────────────────────────────────
    pre_energy_total = np.sum(dc_removed ** 2)

    filtered = butterworth_lpf(
        dc_removed,
        fs,
    )

    post_energy_total = np.sum(filtered ** 2)

    retained_pct = (
        100.0 * post_energy_total /
        max(pre_energy_total, 1e-9)
    )

    print(
        f"  filter: energy {pre_energy_total:.0f} -> "
        f"{post_energy_total:.0f} "
        f"({retained_pct:.1f}% retained)"
    )

    if post_energy_total > pre_energy_total * 1.5:
        print(
            "[WARN] filter increased total signal energy -- "
            "check cutoff/fs"
        )

    # ─────────────────────────────────────────────────────────
    # Step 6: Aggregate detection energy
    # ─────────────────────────────────────────────────────────
    detection_energy = compute_detection_energy(filtered)

    # Match detect_active_phase() baseline-energy calculation
    if args.baseline_sec is not None:
        baseline_sec_for_detection = args.baseline_sec
    else:
        baseline_sec_for_detection = 1.0

    n_baseline = max(
        1,
        int(baseline_sec_for_detection * fs),
    )

    baseline_energy = detection_energy[:n_baseline]
    baseline_mean = baseline_energy.mean()
    baseline_std = baseline_energy.std()

    # ─────────────────────────────────────────────────────────
    # Step 7: Active-phase detection configuration
    # ─────────────────────────────────────────────────────────
    detect_kwargs = {}

    # Explicit CLI overrides
    if args.k_std is not None:
        detect_kwargs["k_std"] = args.k_std

    if args.min_duration is not None:
        detect_kwargs["min_duration_sec"] = args.min_duration

    if args.max_duration is not None:
        detect_kwargs["max_duration_sec"] = args.max_duration

    if args.baseline_sec is not None:
        detect_kwargs["baseline_sec"] = args.baseline_sec

    # No overrides -> exact per-class v1 configuration
    if not detect_kwargs:
        activity = path.parent.name
        group = CLASS_PHASE_GROUP.get(
            activity,
            "sharp",
        )

        if group is None:
            print(
                f"\nActivity '{activity}' -> group=None "
                f"(static): no active-phase detection attempted"
            )
            active_span = None
            phase_group = None
        else:
            detect_kwargs = dict(
                PHASE_DETECTION_PARAMS[group]
            )
            active_span = detect_active_phase(
                filtered,
                fs,
                **detect_kwargs,
            )
            phase_group = group

            print(
                f"\nActivity '{activity}' -> "
                f"group='{group}', "
                f"params={detect_kwargs}"
            )
    else:
        print(
            f"\nUsing manual detection override: "
            f"{detect_kwargs}"
        )

        # A manually overridden run still needs a valid call.
        active_span = detect_active_phase(
            filtered,
            fs,
            **detect_kwargs,
        )
        phase_group = "manual"

    print(
        f"Detected active phase: {active_span}"
    )

    # Detection threshold actually used by detect_active_phase()
    used_k_std = detect_kwargs.get(
        "k_std",
        4.0,
    )

    threshold = baseline_mean + used_k_std * baseline_std

    # ─────────────────────────────────────────────────────────
    # Step 8: Windowing / resampling inspection
    # ─────────────────────────────────────────────────────────
    window_info = build_window_info(
        filtered,
        fs,
        active_span,
        window_sec=WINDOW_SEC,
        stride_sec=STRIDE_SEC,
        target_samples=TARGET_SAMPLES,
        overlap_threshold=0.5,
    )

    print_window_summary(window_info)

    # Also run the REAL windowing function so the inspector confirms
    # that make_windows() itself still produces the expected windows.
    actual_windows, kept_count, dropped_count = make_windows(
        filtered,
        fs,
        active_span=active_span,
    )

    print(
        f"\n  make_windows() result: "
        f"{len(actual_windows)} window(s), "
        f"{kept_count} kept, {dropped_count} dropped"
    )

    if actual_windows:
        unique_shapes = sorted(
            set(window.shape for window in actual_windows)
        )
        print(
            f"  output window shape(s): {unique_shapes}"
        )

        expected_shape = (
            TARGET_SAMPLES,
            filtered.shape[1],
        )

        if all(window.shape == expected_shape
               for window in actual_windows):
            print(
                f"  [OK] all window shapes are "
                f"{expected_shape}"
            )
        else:
            print(
                f"  [WARN] unexpected window shape detected"
            )

    # ─────────────────────────────────────────────────────────
    # Sweep mode
    # ─────────────────────────────────────────────────────────
    if args.sweep:
        print(
            "\nSweeping k_std against this trial "
            "(exploratory only):"
        )
        print(
            "Note: each row uses min_duration_sec=0.2, "
            "so this intentionally does NOT reproduce every "
            "class-specific v1 configuration."
        )

        print(
            f"\n{'k_std':>6}  "
            f"{'detected span':>20}  "
            f"{'duration':>10}"
        )

        for k_std in [
            1.5,
            2.0,
            2.5,
            3.0,
            3.5,
            4.0,
            4.5,
            5.0,
            6.0,
        ]:
            span = detect_active_phase(
                filtered,
                fs,
                k_std=k_std,
                min_duration_sec=0.2,
            )

            if span:
                print(
                    f"{k_std:6.1f}  "
                    f"{span[0]:8.2f}s - "
                    f"{span[1]:6.2f}s  "
                    f"{span[1] - span[0]:8.2f}s"
                )
            else:
                print(
                    f"{k_std:6.1f}  "
                    f"{'none detected':>20}"
                )

        print(
            "\nCompare each detected span against the visual "
            "transient in the raw / filtered signal. "
            "Use the class-specific v1 parameters when deciding "
            "the final locked configuration."
        )

        return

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
        f"1. Raw ({col}) — real captured points only"
    )
    axes[0].legend(loc="upper right")

    # ── Plot 2: Interpolated
    axes[1].plot(
        t_uniform,
        signal[:, args.subcarrier],
        "-",
        lw=1,
        label="interpolated",
    )
    axes[1].plot(
        t_real,
        raw_sc,
        "o",
        ms=3,
        alpha=0.6,
        label="real samples",
    )
    axes[1].set_title(
        f"2. Interpolated onto uniform grid @ "
        f"{fs:.1f} Hz — real points should sit on the line"
    )
    axes[1].legend(loc="upper right")

    # ── Plot 3: DC removed
    axes[2].plot(
        t_uniform,
        dc_removed[:, args.subcarrier],
        "-",
        lw=1,
    )
    axes[2].axhline(
        0,
        lw=0.5,
        ls="--",
    )
    axes[2].set_title(
        "3. After DC removal — baseline should be largely centered"
    )

    # ── Plot 4: Filtered
    axes[3].plot(
        t_uniform,
        filtered[:, args.subcarrier],
        "-",
        lw=1.2,
    )
    axes[3].axhline(
        0,
        lw=0.5,
        ls="--",
    )
    axes[3].set_title(
        "4. After Butterworth LPF — transient should survive, "
        "high-frequency noise should smooth out"
    )

    # ── Plot 5: Aggregate energy used for detection
    axes[4].plot(
        t_uniform,
        detection_energy,
        lw=1.1,
        label="aggregate CSI energy",
    )

    axes[4].axhline(
        baseline_mean,
        lw=0.8,
        ls="--",
        label="baseline mean",
    )

    axes[4].axhline(
        threshold,
        lw=1.0,
        ls=":",
        label=(
            f"detection threshold "
            f"(mean + {used_k_std:g}σ)"
        ),
    )

    if active_span is not None:
        axes[4].axvspan(
            active_span[0],
            active_span[1],
            alpha=0.15,
            label="detected active phase",
        )

    axes[4].set_title(
        "5. Aggregate energy used by detect_active_phase() "
        "across all 56 subcarriers"
    )
    axes[4].set_ylabel("Σ signal²")
    axes[4].legend(loc="upper right")

    # ── Plot 6: Windowing / resampling
    axes[5].plot(
        t_uniform,
        filtered[:, args.subcarrier],
        lw=1.0,
        alpha=0.7,
        label=f"{col} filtered",
    )

    for i, item in enumerate(window_info):
        if item["kept"]:
            alpha = 0.18

            axes[5].axvspan(
                item["start_sec"],
                item["end_sec"],
                alpha=alpha,
            )

            # Window index at top of the plot
            midpoint = (
                item["start_sec"] + item["end_sec"]
            ) / 2.0

            axes[5].text(
                midpoint,
                0.96,
                f"W{i}",
                transform=axes[5].get_xaxis_transform(),
                ha="center",
                va="top",
                fontsize=8,
            )
        else:
            axes[5].axvspan(
                item["start_sec"],
                item["end_sec"],
                alpha=0.06,
            )

    if active_span is not None:
        axes[5].axvspan(
            active_span[0],
            active_span[1],
            alpha=0.10,
        )

    axes[5].set_title(
        f"6. Windowing — {WINDOW_SEC:.2f}s window / "
        f"{STRIDE_SEC:.2f}s stride / "
        f"{TARGET_SAMPLES} samples after resampling"
    )
    axes[5].set_xlabel("time (s)")
    axes[5].legend(loc="upper right")

    # ─────────────────────────────────────────────────────────
    # Common annotations
    # ─────────────────────────────────────────────────────────
    if active_span is not None:
        for ax in axes[:4]:
            ax.axvspan(
                active_span[0],
                active_span[1],
                alpha=0.12,
            )

    # Quality-gate warning in plot title if failed
    gate_status = (
        "PASS"
        if quality["passed"]
        else "FAIL — pipeline would reject this trial"
    )

    phase_text = (
        f"{phase_group}"
        if phase_group is not None
        else "none"
    )

    fig.suptitle(
        f"Pipeline inspection: {path.name}\n"
        f"quality gate: {gate_status} | "
        f"phase group: {phase_text} | "
        f"active span: {active_span}",
        fontsize=13,
    )

    for ax in axes:
        ax.grid(alpha=0.3)

    fig.tight_layout(
        rect=(0, 0, 1, 0.96)
    )

    out_path = (
        Path(args.out)
        if args.out
        else path.with_suffix(".inspect.png")
    )

    fig.savefig(
        out_path,
        dpi=120,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()