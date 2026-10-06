#!/usr/bin/env python3
"""
preprocess_pipeline_v1.py — Preprocessing Pipeline v1
========================================================
Capstone Fall Detection DTETI UGM 2026 | B-02 | P2

Reads per-activity trial CSVs produced by csi_logger_headless.py
(columns: seq, timestamp_us, rssi, sc_000 ... sc_055) and produces
windowed [150, k] arrays ready for the model, following the pipeline order:

    interpolate (real timestamps) -> DC removal -> Butterworth LPF
    -> windowing (1.5s / 0.25s stride, resampled to 150 samples)
    -> PCA (fit once, all classes combined) -> StandardScaler

NOTE:
    Active-phase detection / event-based window selection is intentionally
    NOT used in this version. Every valid sliding window from the filtered
    trial is retained so the CNN + GRU can learn the temporal context within
    each window.

Usage:
    python preprocess_pipeline_v1.py --data ./dataset --out ./processed/v1

    Optional similarity-based labeling (see preprocessing/similarity/ and
    similarity_results/SIMILARITY_DESIGN.md); the default
    --labeling all_windows is the plain v1 behavior described above:
    python preprocess_pipeline_v1.py --data ./dataset \
        --out ./processed/v1_sim --labeling similarity

Expected input layout:
    dataset/
      walk/csi_walk_001_143201.csv
      fall/csi_fall_001_143512.csv
      ...
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, lfilter, lfiltic
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


# ── Locked pipeline config ──────────────────────────────────
WINDOW_SEC     = 1.5
STRIDE_SEC     = 0.25
TARGET_SAMPLES = 150
BUTTER_ORDER   = 4
BUTTER_CUTOFF  = 20.0
DC_EMA_TAU_SEC = 3.0
PCA_K          = 12
EXPECTED_TRIAL_SEC = 4.0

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
def window_start_indices(
    n_samples: int,
    fs: float,
    window_sec=WINDOW_SEC,
    stride_sec=STRIDE_SEC
):
    """
    Start sample index of every sliding window on the uniform grid.

    Single implementation of the v1 window grid (shared with the
    similarity relabeler). Returns (starts ndarray[int64], win_len);
    starts is empty when win_len < 2 or n_samples < win_len.
    """
    win_len = int(
        window_sec * fs
    )

    stride_len = int(
        stride_sec * fs
    )

    if win_len < 2 or n_samples < win_len:
        return np.zeros(0, dtype=np.int64), win_len

    starts = np.array(
        range(
            0,
            n_samples - win_len + 1,
            stride_len
        ),
        dtype=np.int64
    )

    return starts, win_len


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
    starts, win_len = window_start_indices(
        len(signal),
        fs,
        window_sec=window_sec,
        stride_sec=stride_sec
    )

    windows = []

    if len(starts) == 0:
        return windows, 0, 0

    for start in starts:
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


# ── Per-trial pipeline ──────────────────────────────────────
def process_trial(
    path: Path,
    activity: str,
    verbose=False,
    return_meta=False
):
    """
    Run one trial through the v1 cleaning chain and window it.

    Default: returns the list of [150, 56] windows (as always).
    return_meta=True: returns (windows, meta) where meta holds
    status (TOO_FEW_ROWS / INTERP_FAILED / REJECTED_DURATION /
    REJECTED_SAMPLE_RATE / NO_WINDOWS / ERROR / OK), fs, interp
    (amplitude A after interpolation, before DC removal), filtered
    (the array passed to make_windows), window_starts, win_len, diag,
    and error_stage on ERROR.
    """
    meta = {
        "status": None,
        "fs": None,
        "interp": None,
        "filtered": None,
        "window_starts": np.zeros(0, dtype=np.int64),
        "win_len": 0,
        "diag": {},
    }

    def _done(windows, status):
        meta["status"] = status

        if return_meta:
            return windows, meta

        return windows

    stage = "load"

    try:
        df = load_trial(path)

        if len(df) < 10:
            print(
                f"    [WARN] {path.name}: "
                f"too few valid rows ({len(df)}), skipping"
            )
            return _done([], "TOO_FEW_ROWS")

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
            return _done([], "INTERP_FAILED")

        # Amplitude A (before DC removal reassigns `signal`)
        meta["interp"] = signal.copy()
        meta["fs"] = fs
        meta["diag"] = diag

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
            return _done([], "REJECTED_DURATION")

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
            return _done([], "REJECTED_SAMPLE_RATE")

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

        meta["filtered"] = signal

        windows, kept, dropped = make_windows(
            signal,
            fs
        )

        meta["window_starts"], meta["win_len"] = (
            window_start_indices(
                len(signal),
                fs
            )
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

        return _done(
            windows,
            "OK" if windows else "NO_WINDOWS"
        )

    except Exception as e:
        print(
            f"    [ERROR] {path.name} "
            f"failed at stage '{stage}': {e}"
        )
        meta["error_stage"] = stage
        return _done([], "ERROR")


# ── Similarity-based labeling (--labeling similarity) ──────
# Only used when --labeling similarity is given. The similarity package is
# imported lazily so the default all_windows path is untouched.
SIM_REVIEW_OK_STATUSES = ("OK", "STATIC_OK", "ADL_REPORT_ONLY")

LOC_COLUMNS = [
    "trial_id", "file", "activity", "fs", "duration",
    "s_half", "s_overlap_min", "s_thirds_min", "s_coarse", "T_coarse",
    "coarse_changed", "energy_log_ratio", "r_peak", "t_peak", "onset",
    "offset", "onset_sim", "s_ref_min", "T_fine", "sim_confirmed",
    "status", "flags", "n_windows", "n_fall", "n_prefall", "n_postfall",
    "n_ambiguous", "n_full", "n_kept", "excluded",
]
CURVE_COLUMNS = [
    "trial_id", "file", "activity", "t_sec", "r_E_dex", "s_ref", "s_adj",
]
WINDOW_COLUMNS = [
    "trial_id", "file", "activity", "window_idx", "start_sec", "end_sec",
    "coverage", "contains_peak", "role", "final_label", "kept",
]
WINDOW_COUNT_COLUMNS = [
    "class", "n_trials", "n_trials_gated", "n_trials_kept",
    "n_trials_excluded", "windows_before", "windows_after", "n_fall",
    "n_prefall", "n_postfall", "n_ambiguous", "n_full", "n_dropped",
]
REVIEW_COLUMNS = [
    "trial_id", "file", "activity", "status", "flags", "reason",
    "excluded", "plot_path",
]
ROLE_NAMES = ("fall", "prefall", "postfall", "ambiguous", "full")


def _v1_constants():
    """v1 processing constants passed to the similarity config hash."""
    return {
        "DC_EMA_TAU_SEC": DC_EMA_TAU_SEC,
        "BUTTER_ORDER": BUTTER_ORDER,
        "BUTTER_CUTOFF": BUTTER_CUTOFF,
        "WINDOW_SEC": WINDOW_SEC,
        "STRIDE_SEC": STRIDE_SEC,
    }


def _similarity_setup(args):
    """Validate the similarity config and load the thresholds before any
    processing. Fatal problems print [ERROR] and exit(1); nothing is
    written."""
    preprocessing_dir = Path(__file__).resolve().parents[1]

    if str(preprocessing_dir) not in sys.path:
        sys.path.insert(0, str(preprocessing_dir))

    from similarity.config import (
        SIMILARITY_CONFIG,
        THRESHOLDS_PATH,
        V1_EQUIVALENT,
        validate_config,
    )
    from similarity.relabel import load_thresholds

    cfg = dict(SIMILARITY_CONFIG)

    if args.sim_v1_equivalent:
        cfg.update(V1_EQUIVALENT)

    v1c = _v1_constants()

    report_dir = Path(args.sim_report_dir)

    # Default: the calibration output of calibrate_threshold.py
    # (= <default sim-report-dir>/calibration/thresholds.json), also when
    # the reports go to another --sim-report-dir.
    thr_path = (
        Path(args.thresholds)
        if args.thresholds
        else THRESHOLDS_PATH
    )

    try:
        validate_config(cfg, v1c)
    except ValueError as e:
        print(f"[ERROR] invalid SIMILARITY_CONFIG: {e}")
        sys.exit(1)

    try:
        thr = load_thresholds(thr_path, cfg, v1c)
    except (FileNotFoundError, ValueError) as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    with open(thr_path, "r", encoding="utf-8") as f:
        recommended_method = json.load(f)["recommended"]["method"]

    resolved_method = (
        recommended_method
        if cfg["threshold_method"] == "auto"
        else cfg["threshold_method"]
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print(
        f"[INFO] similarity labeling: "
        f"threshold_method={cfg['threshold_method']} "
        f"({resolved_method}), "
        f"T_coarse={thr['T_coarse']:.5f}, "
        f"T_fine={thr['T_fine']:.5f}, "
        f"static_energy_flag_dex="
        f"{thr['static_energy_flag_dex']:.5f}, "
        f"v1_equivalent={bool(args.sim_v1_equivalent)}"
    )
    print(f"[INFO] thresholds: {thr_path}")
    print(f"[INFO] similarity reports: {report_dir}")

    return {
        "cfg": cfg,
        "thr": thr,
        "thr_path": thr_path,
        "resolved_method": resolved_method,
        "report_dir": report_dir,
        "v1_equivalent": bool(args.sim_v1_equivalent),
    }


def _role_counts(window_rows, kept_only=False):
    counts = Counter(
        r["role"]
        for r in window_rows
        if r["kept"] or not kept_only
    )
    return {role: int(counts.get(role, 0)) for role in ROLE_NAMES}


def _window_count_rows(records, per_class_counts):
    """Rows of relabel/window_counts_before_after.csv: one per processed
    class plus ALL_FALL, ALL_NONFALL and TOTAL. Role counts are over all v1
    windows (kept and dropped); windows_before is the v1 count per folder."""

    def _row(name, recs, before):
        window_rows = [w for r in recs for w in r["res"].window_rows]
        roles = _role_counts(window_rows)
        after = sum(len(r["res"].labels) for r in recs)
        return {
            "class": name,
            "n_trials": len(recs),
            "n_trials_gated": sum(1 for r in recs if r["gated"]),
            "n_trials_kept": sum(1 for r in recs if r["res"].labels),
            "n_trials_excluded": sum(1 for r in recs if r["res"].excluded),
            "windows_before": int(before),
            "windows_after": int(after),
            **{f"n_{role}": roles[role] for role in ROLE_NAMES},
            "n_dropped": int(before - after),
        }

    rows = []

    for cls, before in per_class_counts.items():
        recs = [r for r in records if r["activity"] == cls]
        rows.append(_row(cls, recs, before))

    for name, pick in (
        ("ALL_FALL", lambda c: c.startswith("fall_")),
        ("ALL_NONFALL", lambda c: not c.startswith("fall_")),
        ("TOTAL", lambda c: True),
    ):
        classes = [c for c in per_class_counts if pick(c)]
        recs = [r for r in records if r["activity"] in classes]
        before = sum(per_class_counts[c] for c in classes)
        rows.append(_row(name, recs, before))

    return rows


def _similarity_by_class(records, classes):
    """Per-class descriptive similarity statistics (the ADL report-only
    block of relabel_summary.json), over gated trials."""

    def _med(values):
        a = np.asarray(values, dtype=np.float64)
        a = a[np.isfinite(a)]
        return float(np.median(a)) if len(a) else None

    def _min(values):
        a = np.asarray(values, dtype=np.float64)
        a = a[np.isfinite(a)]
        return float(np.min(a)) if len(a) else None

    out = {}

    for cls in classes:
        rows = [
            r["res"].report_row
            for r in records
            if r["activity"] == cls and r["gated"]
        ]
        computed = [
            row for row in rows
            if row["coarse_changed"] is not None
        ]
        n = len(computed)
        out[cls] = {
            "n_trials": len(rows),
            "n_trials_similarity": n,
            "median_s_coarse": _med([row["s_coarse"] for row in computed]),
            "min_s_coarse": _min([row["s_coarse"] for row in computed]),
            "share_coarse_changed": (
                sum(1 for row in computed if row["coarse_changed"]) / n
                if n else None
            ),
            "share_segment_found": (
                sum(1 for row in computed if np.isfinite(row["onset"])) / n
                if n else None
            ),
            "median_r_peak": _med([row["r_peak"] for row in computed]),
            "median_onset": _med([row["onset"] for row in computed]),
            "median_offset": _med([row["offset"] for row in computed]),
        }

    return out


def _plot_wanted(rec, policy, in_review):
    if policy == "none" or not rec["res"].curve_rows:
        return False
    if policy == "all":
        return True
    # "falls_and_flagged"
    return rec["activity"].startswith("fall_") or in_review


def _similarity_reports(sim, records, per_class_counts):
    """After the trial loop: fingerprint + exclusion checks, then every
    localization/, relabel/ and review/ report. Runs BEFORE the npz is
    saved; writer exceptions propagate (fatal)."""
    from similarity import reporting
    from similarity.config import data_fingerprint
    from similarity.relabel import REASONS

    cfg, thr = sim["cfg"], sim["thr"]
    report_dir = sim["report_dir"]
    classes = list(per_class_counts)

    # ── Data fingerprint ─────────────────────────────────────
    excl = set(thr["exclude_classes"])
    gated_keys = [
        f"{r['activity']}/{r['file']}"
        for r in records
        if r["gated"] and r["activity"] not in excl
    ]
    fp_recomputed = data_fingerprint(gated_keys, thr["exclude_classes"])
    fp_stored = thr["data_fingerprint"]
    fp_match = None if fp_stored is None else (fp_stored == fp_recomputed)

    if fp_match is False:
        print(
            f"[WARN] calibration data differs from current dataset "
            f"(fingerprint {fp_stored}!={fp_recomputed}) -- "
            f"consider re-running calibrate_threshold.py"
        )

    # ── Fall exclusion share ─────────────────────────────────
    gated_falls = [
        r for r in records
        if r["gated"] and r["activity"].startswith("fall_")
    ]
    n_fall_excl = sum(1 for r in gated_falls if r["res"].excluded)
    excluded_frac = (
        n_fall_excl / len(gated_falls) if gated_falls else 0.0
    )

    if excluded_frac > cfg["max_fall_exclusion_frac"]:
        print(
            f"[WARN] {n_fall_excl}/{len(gated_falls)} fall trials were "
            f"excluded (> max_fall_exclusion_frac) -- inspect "
            f"review/manual_review.csv / localization plots before training"
        )

    # ── Review set + plots ───────────────────────────────────
    review = []
    plot_paths = {}

    for r in records:
        res = r["res"]
        is_fall_or_static = (
            r["activity"].startswith("fall_")
            or r["activity"] == "static"
        )
        in_review = (
            res.status not in SIM_REVIEW_OK_STATUSES
            or (is_fall_or_static and bool(res.flags))
        )

        if _plot_wanted(r, cfg["plot_localization"], in_review):
            rel = (
                Path("localization") / "plots"
                / r["activity"] / f"{Path(r['file']).stem}.png"
            )
            row = res.report_row
            curves = {
                "t": [c["t_sec"] for c in res.curve_rows],
                "r_E": [c["r_E_dex"] for c in res.curve_rows],
                "s_ref": [c["s_ref"] for c in res.curve_rows],
                "s_adj": [c["s_adj"] for c in res.curve_rows],
            }
            loc = {
                "onset": row["onset"],
                "peak": row["t_peak"],
                "offset": row["offset"],
            }
            title = (
                f"{r['file']} | {res.status}"
                + (f" [{';'.join(res.flags)}]" if res.flags else "")
                + f" | s_coarse={row['s_coarse']:.3f} "
                f"(T={row['T_coarse']:.3f}) | "
                f"kept {row['n_kept']}/{row['n_windows']}"
            )
            if reporting.plot_localization(
                report_dir / rel, curves, loc, res.window_rows, title,
                T_fine=thr["T_fine"], energy_floor=cfg["energy_floor_dex"],
            ):
                plot_paths[r["file"]] = rel.as_posix()

        if in_review:
            review.append({
                "trial_id": res.report_row["trial_id"],
                "file": r["file"],
                "activity": r["activity"],
                "status": res.status,
                "flags": ";".join(res.flags),
                "reason": REASONS.get(res.status, ""),
                "excluded": res.excluded,
                "plot_path": None,     # filled below
            })

    for row in review:
        row["plot_path"] = plot_paths.get(row["file"], "")

    # ── Per-trial / per-window / curve CSVs ─────────────────
    loc_dir = report_dir / "localization"
    relabel_dir = report_dir / "relabel"

    reporting.write_csv(
        [r["res"].report_row for r in records],
        loc_dir / "localization_per_trial.csv",
        columns=LOC_COLUMNS,
    )
    reporting.write_csv(
        [c for r in records for c in r["res"].curve_rows],
        loc_dir / "curves.csv",
        columns=CURVE_COLUMNS,
    )
    reporting.write_csv(
        [w for r in records for w in r["res"].window_rows],
        relabel_dir / "window_labels.csv",
        columns=WINDOW_COLUMNS,
    )

    count_rows = _window_count_rows(records, per_class_counts)
    reporting.write_csv(
        count_rows,
        relabel_dir / "window_counts_before_after.csv",
        columns=WINDOW_COUNT_COLUMNS,
    )
    reporting.write_csv(
        review,
        report_dir / "review" / "manual_review.csv",
        columns=REVIEW_COLUMNS,
    )

    # ── relabel_summary.json ─────────────────────────────────
    status_counts = {}
    for cls in classes:
        status_counts[cls] = dict(Counter(
            r["res"].status for r in records if r["activity"] == cls
        ))
    status_counts_total = dict(Counter(r["res"].status for r in records))

    final_labels = [lab for r in records for lab in r["res"].labels]
    n_fall_after = sum(1 for lab in final_labels if lab.startswith("fall_"))
    n_fall_before = sum(
        n for c, n in per_class_counts.items() if c.startswith("fall_")
    )
    total_before = sum(per_class_counts.values())

    def _trial_entry(r):
        return {
            "trial_id": r["res"].report_row["trial_id"],
            "file": r["file"],
            "activity": r["activity"],
            "status": r["res"].status,
            "flags": ";".join(r["res"].flags),
        }

    summary = {
        "labeling": "similarity",
        "similarity_version": cfg["version"],
        "v1_equivalent": sim["v1_equivalent"],
        "threshold_method": thr["threshold_method"],
        "threshold_method_resolved": sim["resolved_method"],
        "T_coarse": thr["T_coarse"],
        "T_fine": thr["T_fine"],
        "static_energy_flag_dex": thr["static_energy_flag_dex"],
        "thresholds_path": str(sim["thr_path"]),
        "config_hash": thr["config_hash"],
        "data_fingerprint_stored": fp_stored,
        "data_fingerprint_recomputed": fp_recomputed,
        "fingerprint_match": fp_match,
        "policies": {
            k: cfg[k] for k in (
                "prefall_policy", "postfall_policy", "ambiguous_policy",
                "fall_review_policy", "partial_policy", "static_flag_policy",
            )
        },
        "n_trials": len(records),
        "n_trials_gated": sum(1 for r in records if r["gated"]),
        "windows_before": int(total_before),
        "windows_after": len(final_labels),
        "binary_counts": {
            "before": {
                "fall": int(n_fall_before),
                "nonfall": int(total_before - n_fall_before),
            },
            "after": {
                "fall": int(n_fall_after),
                "nonfall": int(len(final_labels) - n_fall_after),
            },
        },
        "windows_by_class_before": dict(per_class_counts),
        "windows_by_class_after": {
            cls: sum(
                len(r["res"].labels)
                for r in records if r["activity"] == cls
            )
            for cls in classes
        },
        "windows_by_class_role_before": {
            cls: _role_counts([
                w for r in records if r["activity"] == cls
                for w in r["res"].window_rows
            ])
            for cls in classes
        },
        "windows_by_class_role_after": {
            cls: _role_counts([
                w for r in records if r["activity"] == cls
                for w in r["res"].window_rows
            ], kept_only=True)
            for cls in classes
        },
        "final_label_counts": dict(Counter(final_labels)),
        "status_counts": status_counts,
        "status_counts_total": status_counts_total,
        "n_fall_trials_gated": len(gated_falls),
        "n_fall_trials_excluded": n_fall_excl,
        "excluded_frac": float(excluded_frac),
        "excluded_trials": [
            _trial_entry(r) for r in records if r["res"].excluded
        ],
        "flagged_trials": [
            _trial_entry(r) for r in records
            if r["gated"]
            and (r["activity"].startswith("fall_")
                 or r["activity"] == "static")
            and (r["res"].status not in ("OK", "STATIC_OK")
                 or r["res"].flags)
        ],
        "similarity_by_class": _similarity_by_class(records, classes),
    }

    reporting.write_json(summary, relabel_dir / "relabel_summary.json")

    print(
        f"[SAVED] similarity reports under {report_dir} "
        f"(localization/, relabel/, review/; "
        f"{len(plot_paths)} localization plot(s))"
    )
    print(
        f"[INFO] windows before -> after similarity relabeling: "
        f"{total_before} -> {len(final_labels)} "
        f"(fall {n_fall_before} -> {n_fall_after}); "
        f"fall trials excluded {n_fall_excl}/{len(gated_falls)} "
        f"(excluded_frac={excluded_frac:.3f})"
    )

    return {
        "fingerprint": {
            "stored": fp_stored,
            "recomputed": fp_recomputed,
            "match": fp_match,
        },
        "counts": {
            "n_trials": len(records),
            "n_trials_gated": summary["n_trials_gated"],
            "windows_before": int(total_before),
            "windows_after": len(final_labels),
            "fall_windows_before": int(n_fall_before),
            "fall_windows_after": int(n_fall_after),
            "n_fall_trials_gated": len(gated_falls),
            "n_fall_trials_excluded": n_fall_excl,
            "excluded_frac": float(excluded_frac),
            "status_counts": status_counts_total,
        },
    }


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
        "--labeling",
        choices=["all_windows", "similarity"],
        default="all_windows",
        help=(
            "all_windows (default): every window gets the folder "
            "label, as in plain v1. similarity: localize the fall "
            "with cosine similarity and relabel/drop windows "
            "(needs calibrate_threshold.py output)"
        )
    )

    ap.add_argument(
        "--sim-report-dir",
        default=str(
            Path(__file__).resolve().parents[1]
            / "similarity_results"
        ),
        help=(
            "similarity mode: folder for localization/, relabel/ "
            "and review/ reports (default: "
            "preprocessing/similarity_results)"
        )
    )

    ap.add_argument(
        "--thresholds",
        default=None,
        help=(
            "similarity mode: thresholds.json from "
            "calibrate_threshold.py (default: "
            "preprocessing/similarity_results/calibration/"
            "thresholds.json)"
        )
    )

    ap.add_argument(
        "--sim-v1-equivalent",
        action="store_true",
        help=(
            "similarity mode: apply the V1_EQUIVALENT policy "
            "overrides (keep every window with the folder label) "
            "-- ablation that must reproduce plain v1 arrays"
        )
    )

    args = ap.parse_args()

    sim = None

    if args.labeling == "similarity":
        sim = _similarity_setup(args)
    elif args.sim_v1_equivalent:
        print(
            "[WARN] --sim-v1-equivalent is ignored "
            "with --labeling all_windows"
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

    all_windows = []
    all_labels = []
    all_trial_ids = []
    per_class_counts = {}

    # Similarity mode only: aligned per-window metadata + per-trial results
    all_trial_class = []
    all_window_role = []
    all_window_start_sec = []
    all_source_file = []
    sim_records = []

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
        n_kept = 0

        for csv_path in csvs:
            if args.verbose:
                print(
                    f"    {csv_path.name}:"
                )

            if sim is None:
                windows = process_trial(
                    csv_path,
                    activity,
                    verbose=args.verbose
                )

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

            else:
                from similarity.relabel import relabel_trial

                windows, meta = process_trial(
                    csv_path,
                    activity,
                    verbose=args.verbose,
                    return_meta=True
                )

                # v1 window count per folder (before relabeling)
                n_windows += len(
                    windows
                )

                res = relabel_trial(
                    activity,
                    meta,
                    windows,
                    sim["cfg"],
                    sim["thr"],
                    source_file=csv_path.name,
                    trial_id=trial_counter
                )

                k = len(res.windows)
                n_kept += k

                all_windows.extend(res.windows)
                all_labels.extend(res.labels)

                # Same trial -> same trial_id (v1 counter)
                all_trial_ids.extend(
                    [trial_counter] * k
                )

                all_trial_class.extend([activity] * k)
                all_window_role.extend(res.roles)
                all_window_start_sec.extend(res.start_sec)
                all_source_file.extend([csv_path.name] * k)

                sim_records.append({
                    "activity": activity,
                    "file": csv_path.name,
                    "gated": meta["status"] == "OK",
                    "res": res,
                })

                del meta

            trial_counter += 1

        per_class_counts[
            activity
        ] = n_windows

        if sim is None:
            print(
                f"    -> {n_windows} windows"
            )
        else:
            print(
                f"    -> {n_windows} windows "
                f"({n_kept} kept after similarity relabeling)"
            )

    sim_info = None

    if sim is not None:
        # Reports are written BEFORE the npz (section 9).
        sim_info = _similarity_reports(
            sim,
            sim_records,
            per_class_counts
        )

    if not all_windows:
        print(
            "[ERROR] no windows produced -- "
            "check dataset path/contents"
        )
        return

    if sim is not None and not any(
        str(lab).startswith("fall_")
        for lab in all_labels
    ):
        print(
            "[ERROR] no fall windows after similarity relabeling "
            "-- check thresholds/review list"
        )
        sys.exit(1)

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

    if sim is None:
        print(
            "Class balance:",
            per_class_counts
        )
    else:
        # Final labels after relabeling (may include relabel names)
        final_class_counts = {
            str(k): int(v)
            for k, v in zip(
                *np.unique(y, return_counts=True)
            )
        }

        print(
            "Class balance:",
            final_class_counts
        )

        print(
            "Class balance by folder (before relabeling):",
            per_class_counts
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

    if sim is None:
        np.savez(
            shared_dir / "filtered_windows.npz",
            X=X,
            y=y,
            trial_id=trial_ids
        )
    else:
        # Same X/y/trial_id as v1 plus 4 aligned (N,) metadata arrays
        # (plain unicode/float, load without pickling).
        np.savez(
            shared_dir / "filtered_windows.npz",
            X=X,
            y=y,
            trial_id=trial_ids,
            trial_class=np.array(all_trial_class),
            window_role=np.array(all_window_role),
            window_start_sec=np.array(
                all_window_start_sec,
                dtype=np.float64
            ),
            source_file=np.array(all_source_file)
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

    manifest = {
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
            "correct for a final production artifact "
            "once a version is locked, but NOT valid "
            "for evaluation (leaks test-trial "
            "statistics into the fit). For evaluation, "
            "use quick_check.py against shared_filtered/, "
            "which fits PCA/scaler fresh per fold.",

        "temporal_context_note":
            "No active-phase/event-based selection. "
            "All valid sliding windows from the "
            "filtered trial are retained so each "
            "1.5s sequence preserves its temporal "
            "context for downstream CNN + GRU evaluation.",
    }

    if sim is not None:
        thr = sim["thr"]

        manifest.update({
            "pipeline_version": "v1_sim",

            "active_phase_selection": True,

            "window_selection": "similarity_localized",

            "class_counts": final_class_counts,

            "class_counts_by_folder": per_class_counts,

            "labeling": "similarity",

            "similarity_config": {
                **sim["cfg"],
                "v1_equivalent": sim["v1_equivalent"],
            },

            "thresholds": {
                "path": str(sim["thr_path"]),
                "threshold_method": thr["threshold_method"],
                "threshold_method_resolved": sim["resolved_method"],
                "T_coarse": thr["T_coarse"],
                "T_fine": thr["T_fine"],
                "static_energy_flag_dex":
                    thr["static_energy_flag_dex"],
                "exclude_classes": thr["exclude_classes"],
            },

            "config_hash": thr["config_hash"],

            "data_fingerprint": sim_info["fingerprint"],

            "counts": sim_info["counts"],

            "similarity_reports": str(sim["report_dir"]),

            "temporal_context_note":
                "Similarity-based labeling: windows come from the "
                "same v1 sliding-window grid; fall trials keep only "
                "windows covering the localized fall segment "
                "(other roles per the similarity_config policies), "
                "static/ADL trials keep all windows. Per-window "
                "role/start/source are in shared_filtered/"
                "filtered_windows.npz; reports in similarity_reports.",
        })

    with open(
        out_root / "manifest.json",
        "w"
    ) as f:
        json.dump(
            manifest,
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
        "\nFor an evaluation-safe "
        "(per-fold-fit) sanity check, run:"
    )

    print(
        f"  python quick_check.py "
        f"--data {shared_dir}"
    )


if __name__ == "__main__":
    main()