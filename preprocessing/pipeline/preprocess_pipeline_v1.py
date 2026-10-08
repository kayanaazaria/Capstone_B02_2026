#!/usr/bin/env python3
"""
preprocess_pipeline_v1.py — Preprocessing Pipeline v1
========================================================
Capstone Fall Detection DTETI UGM 2026 | B-02 | P2

Reads per-activity trial CSVs produced by csi_logger_headless.py
(columns: seq, timestamp_us, rssi, sc_000 ... sc_055) and produces
windowed [150, k] arrays ready for the model, following the pipeline order:

    interpolate (real timestamps) -> DC removal -> optional causal Hampel
    -> Butterworth LPF
    -> windowing (1.5s / 0.25s stride, resampled to 150 samples)
    -> PCA (fit once, all classes combined) -> StandardScaler

NOTE:
    Active-phase detection / event-based window selection is intentionally
    NOT used in this version. Every valid sliding window from the filtered
    trial is retained so the CNN + GRU can learn the temporal context within
    each window.

Usage:
    python preprocess_pipeline_v1.py --data ./dataset --out ./processed/v1

Expected input layout:
    dataset/
      walk/csi_walk_001_143201.csv
      fall/csi_fall_001_143512.csv
      ...
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, lfilter, lfiltic
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

try:
    from .hampel import (
        aggregate_hampel_reports,
        causal_hampel,
        read_fall_annotations,
        summarize_hampel,
        validate_hampel_settings,
    )
except ImportError:
    from hampel import (
        aggregate_hampel_reports,
        causal_hampel,
        read_fall_annotations,
        summarize_hampel,
        validate_hampel_settings,
    )


# ── Locked pipeline config ──────────────────────────────────
WINDOW_SEC     = 1.5
STRIDE_SEC     = 0.25
TARGET_SAMPLES = 150
BUTTER_ORDER   = 4
BUTTER_CUTOFF  = 20.0
DC_EMA_TAU_SEC = 3.0
PCA_K          = 12
EXPECTED_TRIAL_SEC = 4.0
HAMPEL_WINDOW_SAMPLES = 7
HAMPEL_N_SIGMA = 3.5

SC_COLS = [f"sc_{i:03d}" for i in range(56)]


# ── Step 1-2: load + type-cast ──────────────────────────────
def load_trial(path: Path) -> pd.DataFrame:
    """Load one trial CSV, cast numeric, drop unusable rows."""
    df = pd.read_csv(path)
    numeric_cols = ["seq", "timestamp_us", "rssi"] + SC_COLS

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    before = len(df)

    df = (
        df.dropna(subset=["timestamp_us"] + SC_COLS)
          .sort_values("timestamp_us")
    )

    dropped = before - len(df)

    if dropped:
        print(
            f"    [WARN] {path.name}: "
            f"dropped {dropped} unusable rows on load"
        )

    return df.reset_index(drop=True)


# ── Step 3: interpolate onto a uniform time grid ────────────
def interpolate_trial(df: pd.DataFrame, verbose=False):
    """Interpolate each subcarrier onto a uniform grid using real
    timestamp_us gaps -- returns (signal [T,56], sample_rate_hz, diag dict)."""
    t = (
        df["timestamp_us"].values
        - df["timestamp_us"].values[0]
    ) / 1e6

    t, unique_idx = np.unique(
        t,
        return_index=True
    )

    raw = df[SC_COLS].values[unique_idx]

    if len(t) < 2:
        return None, None, {}

    dt_median = np.median(np.diff(t))

    if dt_median <= 0:
        return None, None, {}

    fs = 1.0 / dt_median

    t_uniform = np.arange(
        t[0],
        t[-1],
        dt_median
    )

    signal = np.zeros(
        (len(t_uniform), raw.shape[1])
    )

    for c in range(raw.shape[1]):
        signal[:, c] = np.interp(
            t_uniform,
            t,
            raw[:, c]
        )

    diag = _validate_interpolation(
        t,
        raw,
        t_uniform,
        signal,
        verbose
    )

    return signal, fs, diag


def _validate_interpolation(
    t_real,
    raw,
    t_uniform,
    signal,
    verbose
):
    """Validate the interpolated grid and report its residual at real times.

    Real timestamps are generally between uniform-grid samples, so evaluating
    the resampled signal back at those timestamps is an interpolation residual,
    not an identity check.
    """
    check_vals = np.zeros(
        (len(t_real), raw.shape[1])
    )

    for c in range(raw.shape[1]):
        check_vals[:, c] = np.interp(
            t_real,
            t_uniform,
            signal[:, c]
        )

    max_err = np.max(
        np.abs(check_vals - raw)
    )

    dt = np.diff(t_real)
    dt_median = np.median(dt)

    gap_count = int(
        np.sum(dt > dt_median * 2)
    )

    gap_pct = (
        100 * gap_count / max(len(dt), 1)
    )

    has_nan = bool(
        np.isnan(signal).any()
        or np.isinf(signal).any()
    )

    diag = {
        "n_real_samples": len(t_real),
        "n_interp_samples": len(t_uniform),
        "fs_hz": round(1.0 / dt_median, 1),
        "gap_count": gap_count,
        "gap_pct": round(gap_pct, 1),
        "interp_residual_max": round(
            float(max_err),
            4
        ),
        "has_nan_or_inf": has_nan,
    }

    if verbose:
        print(
            f"      interp: {diag['n_real_samples']} real -> "
            f"{diag['n_interp_samples']} uniform samples @ "
            f"{diag['fs_hz']}Hz, "
            f"{diag['gap_count']} gaps "
            f"({diag['gap_pct']}%), "
            f"interp_residual="
            f"{diag['interp_residual_max']}"
            + (
                "  [NAN/INF!]"
                if has_nan else ""
            )
        )

    if has_nan:
        print(
            "      [WARN] NaN/Inf in interpolated signal"
        )

    return diag


# ── Step 4: DC removal ──────────────────────────────────────
def remove_dc(
    signal: np.ndarray,
    fs: float,
    tau_sec: float = DC_EMA_TAU_SEC
) -> np.ndarray:
    """CAUSAL exponential-moving-average baseline removal."""
    alpha = 1.0 / (
        fs * tau_sec
    )

    b, a = (
        [alpha],
        [1, -(1 - alpha)]
    )

    warm_n = max(
        1,
        int(0.5 * fs)
    )

    baseline = np.zeros_like(
        signal
    )

    for c in range(signal.shape[1]):
        x0 = np.mean(
            signal[:warm_n, c]
        )

        zi = lfiltic(
            b,
            a,
            [x0]
        )

        baseline[:, c], _ = lfilter(
            b,
            a,
            signal[:, c],
            zi=zi
        )

    return signal - baseline


# ── Step 5: Butterworth LPF ─────────────────────────────────
def butterworth_lpf(
    signal: np.ndarray,
    fs: float,
    cutoff=BUTTER_CUTOFF,
    order=BUTTER_ORDER
) -> np.ndarray:
    """CAUSAL Butterworth low-pass filtering using sosfilt."""
    nyq = fs / 2.0

    if cutoff >= nyq:
        cutoff = nyq * 0.9

    sos = butter(
        order,
        cutoff / nyq,
        btype="low",
        output="sos"
    )

    filtered = np.zeros_like(
        signal
    )

    for c in range(signal.shape[1]):
        filtered[:, c] = sosfilt(
            sos,
            signal[:, c]
        )

    return filtered


# ── Step 6: windowing ───────────────────────────────────────
def make_windows(
    signal: np.ndarray,
    fs: float,
    window_sec=WINDOW_SEC,
    stride_sec=STRIDE_SEC,
    target_samples=TARGET_SAMPLES
):
    """
    Generate sliding windows from the ENTIRE filtered trial.

    No active-phase detection or event-based filtering is performed.

    Each window is resampled to exactly [target_samples, 56].
    """
    win_len = int(
        window_sec * fs
    )

    stride_len = int(
        stride_sec * fs
    )

    windows = []

    if win_len < 2 or len(signal) < win_len:
        return windows, 0, 0

    for start in range(
        0,
        len(signal) - win_len + 1,
        stride_len
    ):
        chunk = signal[
            start:start + win_len
        ]

        old_idx = np.linspace(
            0,
            1,
            len(chunk)
        )

        new_idx = np.linspace(
            0,
            1,
            target_samples
        )

        resampled = np.zeros(
            (
                target_samples,
                chunk.shape[1]
            )
        )

        for c in range(chunk.shape[1]):
            resampled[:, c] = np.interp(
                new_idx,
                old_idx,
                chunk[:, c]
            )

        windows.append(
            resampled
        )

    return (
        windows,
        len(windows),
        0
    )


def save_hampel_diagnostics(
    out_root: Path,
    settings: dict,
    reports: list[dict],
) -> dict:
    """Save human-readable and complete Hampel preservation diagnostics."""
    summary = aggregate_hampel_reports(reports)
    diagnostics_dir = out_root / "diagnostics"
    diagnostics_dir.mkdir(parents=True, exist_ok=True)

    json_path = diagnostics_dir / "hampel_diagnostics.json"
    json_path.write_text(
        json.dumps(
            {
                "settings": settings,
                "summary": summary,
                "trials": reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fieldnames = [
        "source_csv",
        "activity",
        "sample_rate_hz",
        "replaced_cells",
        "replacement_pct",
        "affected_timepoints",
        "affected_timepoint_pct",
        "longest_affected_timepoint_run",
        "max_consecutive_replacements_one_channel",
        "energy_retained_pct",
        "max_abs_correction",
        "most_replaced_channel",
        "most_replaced_channel_count",
        "event_start_sec",
        "event_end_sec",
        "event_replacement_pct",
        "event_affected_timepoints",
        "event_longest_affected_timepoint_run",
        "event_energy_retained_pct",
        "event_rms_retained_pct",
        "event_contrast_retained_pct",
    ]
    csv_path = diagnostics_dir / "hampel_diagnostics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for report in reports:
            per_channel = np.asarray(report["per_channel_replacements"])
            most_replaced_channel = int(np.argmax(per_channel))
            event = report["event"] or {}
            writer.writerow(
                {
                    "source_csv": report["source_csv"],
                    "activity": report["activity"],
                    "sample_rate_hz": report["sample_rate_hz"],
                    "replaced_cells": report["replaced_cells"],
                    "replacement_pct": report["replacement_pct"],
                    "affected_timepoints": report["affected_timepoints"],
                    "affected_timepoint_pct": report["affected_timepoint_pct"],
                    "longest_affected_timepoint_run": report[
                        "longest_affected_timepoint_run"
                    ],
                    "max_consecutive_replacements_one_channel": report[
                        "max_consecutive_replacements_one_channel"
                    ],
                    "energy_retained_pct": report["energy_retained_pct"],
                    "max_abs_correction": report["max_abs_correction"],
                    "most_replaced_channel": most_replaced_channel,
                    "most_replaced_channel_count": int(
                        per_channel[most_replaced_channel]
                    ),
                    "event_start_sec": event.get("start_sec"),
                    "event_end_sec": event.get("end_sec"),
                    "event_replacement_pct": event.get("replacement_pct"),
                    "event_affected_timepoints": event.get(
                        "affected_timepoints"
                    ),
                    "event_longest_affected_timepoint_run": event.get(
                        "longest_affected_timepoint_run"
                    ),
                    "event_energy_retained_pct": event.get(
                        "energy_retained_pct"
                    ),
                    "event_rms_retained_pct": event.get("rms_retained_pct"),
                    "event_contrast_retained_pct": event.get(
                        "contrast_retained_pct"
                    ),
                }
            )

    print(f"[SAVED] {json_path}")
    print(f"[SAVED] {csv_path}")
    print(
        "[HAMPEL SUMMARY] "
        f"{summary['replaced_cells']} cells replaced "
        f"({summary['replacement_pct']:.4f}%) across "
        f"{summary['trials']} trials"
    )
    if summary["fall_trials_with_event_diagnostics"]:
        print(
            "[HAMPEL FALL PRESERVATION] median/minimum event energy retained: "
            f"{summary['median_fall_event_energy_retained_pct']:.2f}% / "
            f"{summary['minimum_fall_event_energy_retained_pct']:.2f}%; "
            "median/minimum contrast retained: "
            f"{summary['median_fall_event_contrast_retained_pct']:.2f}% / "
            f"{summary['minimum_fall_event_contrast_retained_pct']:.2f}%"
        )
    return summary


# ── Per-trial pipeline ──────────────────────────────────────
def process_trial(
    path: Path,
    activity: str,
    verbose=False,
    hampel_settings=None,
    event_interval=None,
    source_csv=None,
    return_diagnostics=False,
):
    def finish(windows, diagnostics=None):
        return (windows, diagnostics) if return_diagnostics else windows

    stage = "load"

    try:
        df = load_trial(path)

        if len(df) < 10:
            print(
                f"    [WARN] {path.name}: "
                f"too few valid rows ({len(df)}), skipping"
            )
            return finish([])

        if verbose:
            print(
                f"      load: {len(df)} rows"
            )

        stage = "interpolate"

        signal, fs, diag = interpolate_trial(
            df,
            verbose=verbose
        )

        if signal is None:
            print(
                f"    [WARN] {path.name}: "
                f"interpolation failed, skipping"
            )
            return finish([])

        stage = "quality gate"

        actual_duration = (
            len(signal) / fs
        )

        real_rate = (
            diag["n_real_samples"]
            / actual_duration
            if actual_duration > 0
            else 0
        )

        if actual_duration > (
            EXPECTED_TRIAL_SEC * 1.5
        ):
            print(
                f"    [REJECTED] {path.name}: "
                f"captured duration "
                f"{actual_duration:.2f}s "
                f"is "
                f"{actual_duration / EXPECTED_TRIAL_SEC:.1f}x "
                f"the expected "
                f"{EXPECTED_TRIAL_SEC}s trial -- "
                f"likely burst-delivered backlog packets "
                f"mixing stale data into this trial "
                f"(seen in real logs following high "
                f"packet-loss periods). Skipping."
            )
            return finish([])

        if real_rate < 30:
            print(
                f"    [REJECTED] {path.name}: "
                f"only {real_rate:.1f} real samples/sec "
                f"({diag['n_real_samples']} real samples "
                f"over {actual_duration:.2f}s) -- "
                f"too sparse to trust, most of this window "
                f"would be fabricated by interpolation "
                f"rather than measured. Skipping."
            )
            return finish([])

        stage = "DC removal"

        signal = remove_dc(
            signal,
            fs
        )

        if verbose:
            post_mean = np.abs(
                signal.mean(axis=0)
            ).max()

            print(
                f"      DC removal: "
                f"max residual mean = "
                f"{post_mean:.4f} "
                f"(should be small)"
            )

        hampel_report = None
        if hampel_settings and hampel_settings["enabled"]:
            stage = "causal Hampel filter"
            before_hampel = signal
            signal, replaced = causal_hampel(
                before_hampel,
                window_samples=hampel_settings["window_samples"],
                n_sigma=hampel_settings["n_sigma"],
            )
            hampel_report = summarize_hampel(
                before_hampel,
                signal,
                replaced,
                fs,
                event_interval=event_interval,
            )
            hampel_report.update(
                {
                    "source_csv": (
                        str(source_csv)
                        if source_csv is not None
                        else path.as_posix()
                    ),
                    "activity": activity,
                    "window_samples": hampel_settings["window_samples"],
                    "n_sigma": hampel_settings["n_sigma"],
                    "lookahead_samples": 0,
                }
            )
            if verbose:
                print(
                    "      Hampel: "
                    f"{hampel_report['replaced_cells']} cells replaced "
                    f"({hampel_report['replacement_pct']:.4f}%), "
                    "longest affected-time run="
                    f"{hampel_report['longest_affected_timepoint_run']}"
                )
                if hampel_report["event"] is not None:
                    event = hampel_report["event"]
                    print(
                        "      fall interval: "
                        f"{event['replacement_pct']:.4f}% cells replaced, "
                        f"energy retained={event['energy_retained_pct']:.2f}%, "
                        "contrast retained="
                        f"{event['contrast_retained_pct']:.2f}%"
                    )

        stage = "Butterworth filter"

        pre_energy = np.sum(
            signal ** 2
        )

        signal = butterworth_lpf(
            signal,
            fs
        )

        post_energy = np.sum(
            signal ** 2
        )

        if verbose:
            print(
                f"      filter: energy "
                f"{pre_energy:.0f} -> "
                f"{post_energy:.0f} "
                f"({100 * post_energy / max(pre_energy, 1e-9):.1f}% retained)"
            )

        if post_energy > (
            pre_energy * 1.5
        ):
            print(
                f"    [WARN] {path.name}: "
                f"filter increased signal energy -- "
                f"check cutoff/fs, this shouldn't happen "
                f"for a low-pass filter"
            )

        # ── Windowing ────────────────────────────────────────
        # No phase detection here.
        # Every valid sliding window from the filtered trial is kept.
        stage = "windowing"

        windows, kept, dropped = make_windows(
            signal,
            fs
        )

        if not windows:
            if len(signal) < int(
                WINDOW_SEC * fs
            ):
                print(
                    f"    [WARN] {path.name}: "
                    f"fs={fs:.1f}Hz too low/short "
                    f"for a full {WINDOW_SEC}s window, "
                    f"produced 0 windows"
                )
            else:
                print(
                    f"    [WARN] {path.name}: "
                    f"produced 0 windows"
                )

        elif verbose:
            print(
                f"      windowing: "
                f"{kept} windows kept "
                f"(no active-phase filtering)"
            )

        return finish(windows, hampel_report)

    except Exception as e:
        print(
            f"    [ERROR] {path.name} "
            f"failed at stage '{stage}': {e}"
        )
        return finish([])


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--data",
        required=True,
        help=(
            "dataset/ root "
            "(one folder per activity)"
        )
    )

    ap.add_argument(
        "--out",
        required=True,
        help="output folder for processed windows"
    )

    ap.add_argument(
        "--k",
        type=int,
        default=PCA_K
    )

    ap.add_argument(
        "--verbose",
        action="store_true",
        help="print per-trial, per-stage diagnostics"
    )

    ap.add_argument(
        "--exclude-classes",
        nargs="*",
        default=[],
        help=(
            "activity folder names to skip entirely, "
            "e.g. --exclude-classes fall_sitting"
        )
    )

    ap.add_argument(
        "--hampel",
        action="store_true",
        help=(
            "enable the optional causal past-only Hampel stage after DC "
            "removal and before Butterworth filtering"
        ),
    )

    ap.add_argument(
        "--hampel-window",
        type=int,
        default=HAMPEL_WINDOW_SAMPLES,
        help="number of observed past samples in Hampel history (default: 7)",
    )

    ap.add_argument(
        "--hampel-n-sigma",
        type=float,
        default=HAMPEL_N_SIGMA,
        help="Hampel outlier threshold in scaled MAD units (default: 3.5)",
    )

    ap.add_argument(
        "--fall-annotations",
        type=Path,
        help=(
            "optional fall_intervals.csv used only for Hampel signal-"
            "preservation diagnostics"
        ),
    )

    args = ap.parse_args()

    validate_hampel_settings(
        args.hampel_window,
        args.hampel_n_sigma,
    )

    data_root = Path(
        args.data
    )

    out_root = Path(
        args.out
    )

    out_root.mkdir(
        parents=True,
        exist_ok=True
    )

    hampel_settings = {
        "enabled": bool(args.hampel),
        "window_samples": int(args.hampel_window),
        "n_sigma": float(args.hampel_n_sigma),
        "causal": True,
        "history": "observed prior samples only",
        "lookahead_samples": 0,
        "position": "after_dc_before_butterworth",
    }
    fall_annotations = (
        read_fall_annotations(args.fall_annotations)
        if args.hampel and args.fall_annotations
        else {}
    )

    all_windows = []
    all_labels = []
    all_trial_ids = []
    per_class_counts = {}
    hampel_reports = []

    trial_counter = 0

    for activity_dir in sorted(
        data_root.iterdir()
    ):
        if not activity_dir.is_dir():
            continue

        activity = activity_dir.name

        if activity in args.exclude_classes:
            print(
                f"[{activity}] SKIPPED "
                f"(--exclude-classes)"
            )
            continue

        csvs = sorted(
            activity_dir.glob("*.csv")
        )

        print(
            f"[{activity}] "
            f"{len(csvs)} trial file(s)"
        )

        n_windows = 0

        for csv_path in csvs:
            if args.verbose:
                print(
                    f"    {csv_path.name}:"
                )

            source_csv = csv_path.relative_to(data_root).as_posix()
            event_interval = fall_annotations.get(source_csv)
            if (
                args.hampel
                and args.fall_annotations
                and activity.startswith("fall_")
                and event_interval is None
            ):
                raise ValueError(
                    f"No fall annotation found for {source_csv}"
                )

            windows, hampel_report = process_trial(
                csv_path,
                activity,
                verbose=args.verbose,
                hampel_settings=hampel_settings,
                event_interval=event_interval,
                source_csv=source_csv,
                return_diagnostics=True,
            )

            if hampel_report is not None:
                hampel_reports.append(hampel_report)

            n_windows += len(
                windows
            )

            all_windows.extend(
                windows
            )

            all_labels.extend(
                [activity] * len(windows)
            )

            # Same trial -> same trial_id
            all_trial_ids.extend(
                [trial_counter] * len(windows)
            )

            trial_counter += 1

        per_class_counts[
            activity
        ] = n_windows

        print(
            f"    -> {n_windows} windows"
        )

    if not all_windows:
        print(
            "[ERROR] no windows produced -- "
            "check dataset path/contents"
        )
        return

    X = np.stack(
        all_windows
    )

    y = np.array(
        all_labels
    )

    trial_ids = np.array(
        all_trial_ids
    )

    print(
        f"\nTotal windows: "
        f"{X.shape[0]}  "
        f"shape per window: "
        f"{X.shape[1:]}"
    )

    print(
        "Class balance:",
        per_class_counts
    )

    hampel_summary = (
        save_hampel_diagnostics(
            out_root,
            hampel_settings,
            hampel_reports,
        )
        if args.hampel
        else None
    )

    # ── Shared checkpoint, BEFORE feature selection ─────────
    shared_dir = (
        out_root
        / "shared_filtered"
    )

    shared_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    np.savez(
        shared_dir / "filtered_windows.npz",
        X=X,
        y=y,
        trial_id=trial_ids
    )

    print(
        f"[SAVED] "
        f"{shared_dir / 'filtered_windows.npz'} "
        f"-- shared input for the "
        f"feature-selection/model comparison"
    )

    # ── Step 7: fit PCA once, all classes combined ──────────
    N, T, C = X.shape

    X_flat = X.reshape(
        N * T,
        C
    )

    pca = PCA(
        n_components=args.k
    )

    X_pca_flat = pca.fit_transform(
        X_flat
    )

    X_pca = X_pca_flat.reshape(
        N,
        T,
        args.k
    )

    explained = (
        pca.explained_variance_ratio_
        .cumsum()
    )

    print(
        f"PCA k={args.k} "
        f"explained variance "
        f"(cumulative): "
        f"{explained[-1]:.3f}"
    )

    # ── Step 8: StandardScaler, fit once ────────────────────
    scaler = StandardScaler()

    X_scaled_flat = scaler.fit_transform(
        X_pca.reshape(
            N * T,
            args.k
        )
    )

    X_scaled = X_scaled_flat.reshape(
        N,
        T,
        args.k
    )

    # ── Step 9: shape assertion ─────────────────────────────
    assert X_scaled.shape == (
        N,
        TARGET_SAMPLES,
        args.k
    ), (
        f"shape mismatch: got {X_scaled.shape}, "
        f"expected ({N},{TARGET_SAMPLES},{args.k})"
    )

    print(
        f"[OK] output shape assertion passed: "
        f"{X_scaled.shape}"
    )

    # ── Save ─────────────────────────────────────────────────
    np.savez(
        out_root / "windows.npz",
        X=X_scaled,
        y=y,
        trial_id=trial_ids
    )

    try:
        import subprocess

        git_commit = subprocess.check_output(
            [
                "git",
                "rev-parse",
                "HEAD"
            ],
            stderr=subprocess.DEVNULL
        ).decode().strip()

        git_dirty = bool(
            subprocess.check_output(
                [
                    "git",
                    "status",
                    "--porcelain"
                ],
                stderr=subprocess.DEVNULL
            ).decode().strip()
        )

    except Exception:
        git_commit = (
            "unknown "
            "(not a git repo, "
            "or git unavailable)"
        )
        git_dirty = None

    with open(
        out_root / "manifest.json",
        "w"
    ) as f:
        json.dump(
            {
                "pipeline_version": "v1",

                "active_phase_selection": False,

                "window_selection": (
                    "all_sliding_windows"
                ),

                "git_commit": git_commit,

                "git_dirty_at_run_time": git_dirty,

                "n_windows": int(N),

                "window_shape": [
                    TARGET_SAMPLES,
                    args.k
                ],

                "filtered_window_shape": [
                    TARGET_SAMPLES,
                    56
                ],

                "class_counts":
                    per_class_counts,

                "butter_cutoff_hz":
                    BUTTER_CUTOFF,

                "butter_order":
                    BUTTER_ORDER,

                "dc_ema_tau_sec":
                    DC_EMA_TAU_SEC,

                "hampel":
                    hampel_settings,

                "hampel_summary":
                    hampel_summary,

                "expected_trial_sec":
                    EXPECTED_TRIAL_SEC,

                "window_sec":
                    WINDOW_SEC,

                "stride_sec":
                    STRIDE_SEC,

                "pca_explained_variance":
                    float(explained[-1]),

                "pca_scaler_fit_scope":
                    "FULL DATASET, no train/test split -- "
                    "not valid for held-out evaluation because "
                    "it leaks test-trial statistics. The current "
                    "CNN-GRU evaluation reads manual_labels "
                    "derived from shared_filtered and fits "
                    "transforms inside each training fold.",

                "temporal_context_note":
                    "No active-phase/event-based selection. "
                    "All valid sliding windows from the "
                    "filtered trial are retained so each "
                    "1.5s sequence preserves its temporal "
                    "context for downstream CNN + GRU evaluation.",
            },
            f,
            indent=2
        )

    np.savez(
        out_root / "fitted_transforms.npz",
        pca_components=pca.components_,
        pca_mean=pca.mean_,
        scaler_mean=scaler.mean_,
        scaler_scale=scaler.scale_
    )

    print(
        f"[SAVED] "
        f"{out_root / 'windows.npz'}, "
        f"manifest.json, "
        f"fitted_transforms.npz"
    )

    print(
        "  NOTE: PCA/StandardScaler above were fit "
        "on the FULL dataset (no split) -- "
        "appropriate for a final locked artifact, "
        "not for evaluation."
    )

    print(
        "\nFor grouped CNN-GRU evaluation, apply manual labels to "
        "shared_filtered/filtered_windows.npz, then pass the resulting "
        "manual_labels file to preprocessing/run_comparison.py."
    )


if __name__ == "__main__":
    main()
