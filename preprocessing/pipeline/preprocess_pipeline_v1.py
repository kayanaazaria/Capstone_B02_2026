#!/usr/bin/env python3
"""
preprocess_pipeline_v1.py — Preprocessing Pipeline v1
========================================================
Capstone Fall Detection DTETI UGM 2026 | B-02 | P2

Reads per-activity trial CSVs produced by csi_logger_headless.py
(columns: seq, timestamp_us, rssi, sc_000 ... sc_055) and produces
windowed [150, k] arrays ready for the model, following the locked
pipeline order:

    interpolate (real timestamps) -> DC removal -> Butterworth LPF
    -> windowing (1.5s / 0.5s stride, resampled to 150 samples)
    -> PCA (fit once, all classes combined) -> StandardScaler

Usage:
    python preprocess_pipeline_v1.py --data ./dataset --out ./processed/v1

Expected input layout (what csi_logger_headless.py produces):
    dataset/
      walk/csi_walk_001_143201.csv
      fall/csi_fall_001_143512.csv
      ...
"""

import argparse
import json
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
BUTTER_CUTOFF  = 20.0   # Hz -- adjust to 15 if v1.3 cutoff-sweep favors it
DC_EMA_TAU_SEC = 3.0    # must stay well above worst-case fall duration (1.6s)
                        # or the baseline will start tracking and cancelling
                        # the transient itself -- see remove_dc() docstring
PCA_K          = 12     # placeholder until v1.5 k-sweep picks a final value
EXPECTED_TRIAL_SEC = 4.0  # matches csi_logger_headless.py's trial capture duration --
                           # NOT the same as WINDOW_SEC (the model's sliding window)

# Starting hypotheses only -- these have NOT been validated against real data
# yet. Tune per group using inspect_trial.py's --sweep flag against several
# real trials per class before trusting them.
PHASE_DETECTION_PARAMS = {
    "sharp":     {"k_std": 4.0, "min_duration_sec": 0.25},
    "gradual":   {"k_std": 2.5, "min_duration_sec": 0.3, "max_duration_sec": 1.5},
    "sustained": {"k_std": 2.5, "min_duration_sec": 0.5},
}

CLASS_PHASE_GROUP = {
    "fall_forward": "sharp", "fall_backward": "sharp",
    "fall_sideways": "sharp", "fall_sitting": "sharp",
    "bend": "gradual", "squat_down": "gradual", "squat_stand": "gradual",
    "sit_down": "gradual", "sit_stand": "gradual",
    "walk": "sustained",
    "static": None,  # no detection attempted -- keep every window

}

SC_COLS = [f"sc_{i:03d}" for i in range(56)]  # matches csi_logger_headless.py N_VALID


# ── Step 1-2: load + type-cast ──────────────────────────────
def load_trial(path: Path) -> pd.DataFrame:
    """Load one trial CSV, cast numeric, drop unusable rows."""
    df = pd.read_csv(path)
    numeric_cols = ["seq", "timestamp_us", "rssi"] + SC_COLS
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["timestamp_us"] + SC_COLS).sort_values("timestamp_us")
    dropped = before - len(df)
    if dropped:
        print(f"    [WARN] {path.name}: dropped {dropped} unusable rows on load")
    return df.reset_index(drop=True)


# ── Step 3: interpolate onto a uniform time grid ────────────
def interpolate_trial(df: pd.DataFrame, verbose=False):
    """Interpolate each subcarrier onto a uniform grid using real
    timestamp_us gaps -- returns (signal [T,56], sample_rate_hz, diag dict)."""
    t = (df["timestamp_us"].values - df["timestamp_us"].values[0]) / 1e6
    t, unique_idx = np.unique(t, return_index=True)
    raw = df[SC_COLS].values[unique_idx]

    if len(t) < 2:
        return None, None, {}

    dt_median = np.median(np.diff(t))
    if dt_median <= 0:
        return None, None, {}
    fs = 1.0 / dt_median

    t_uniform = np.arange(t[0], t[-1], dt_median)
    signal = np.zeros((len(t_uniform), raw.shape[1]))
    for c in range(raw.shape[1]):
        signal[:, c] = np.interp(t_uniform, t, raw[:, c])

    diag = _validate_interpolation(t, raw, t_uniform, signal, verbose)
    return signal, fs, diag


def _validate_interpolation(t_real, raw, t_uniform, signal, verbose):
    """Validate the interpolated grid and report its residual at real times.

    Real timestamps are generally between uniform-grid samples, so evaluating
    the resampled signal back at those timestamps is an interpolation residual,
    not an identity check. A large residual can reflect genuine sample-to-
    sample variation and does not by itself prove timestamp misalignment.
    """
    check_vals = np.zeros((len(t_real), raw.shape[1]))
    for c in range(raw.shape[1]):
        check_vals[:, c] = np.interp(t_real, t_uniform, signal[:, c])
    max_err = np.max(np.abs(check_vals - raw))

    dt = np.diff(t_real)
    dt_median = np.median(dt)
    gap_count = int(np.sum(dt > dt_median * 2))
    gap_pct = 100 * gap_count / max(len(dt), 1)

    has_nan = bool(np.isnan(signal).any() or np.isinf(signal).any())

    diag = {
        "n_real_samples": len(t_real), "n_interp_samples": len(t_uniform),
        "fs_hz": round(1.0 / dt_median, 1), "gap_count": gap_count,
        "gap_pct": round(gap_pct, 1), "interp_residual_max": round(float(max_err), 4),
        "has_nan_or_inf": has_nan,
    }
    if verbose:
        print(f"      interp: {diag['n_real_samples']} real -> "
              f"{diag['n_interp_samples']} uniform samples @ {diag['fs_hz']}Hz, "
              f"{diag['gap_count']} gaps ({diag['gap_pct']}%), "
              f"interp_residual={diag['interp_residual_max']}"
              + ("  [NAN/INF!]" if has_nan else ""))
    if has_nan:
        print(f"      [WARN] NaN/Inf in interpolated signal")
    return diag


# ── Step 4: DC removal ──────────────────────────────────────
def remove_dc(signal: np.ndarray, fs: float, tau_sec: float = DC_EMA_TAU_SEC) -> np.ndarray:
    """CAUSAL exponential-moving-average baseline removal -- replaces the
    old whole-trial-mean subtraction, which needed the ENTIRE trial before
    it could compute anything (same non-causal problem filtfilt had).

    This is mathematically a first-order causal HIGH-PASS filter: the
    baseline tracks slow drift (AGC gain shifts, room-level changes) while
    subtracting it lets fast motion-driven fluctuations -- including the
    fall transient -- through mostly untouched, PROVIDED tau_sec stays well
    above the duration of the event you care about (worst-case fall ~1.6s;
    default tau=3.0s gives ~2x margin).

    Warm-started from the first ~0.5s of each trial (your protocol's
    pre-cue baseline period) rather than a cold zero start. Without this,
    each independently-processed trial would show a ~tau-second ramp-up
    artifact at its start that would NEVER occur in the live OPi system,
    where the filter runs continuously and has long since converged before
    any real inference happens -- offline reprocessing needs to simulate
    that already-converged steady state, not a fresh cold start every trial.
    """
    alpha = 1.0 / (fs * tau_sec)
    b, a = [alpha], [1, -(1 - alpha)]
    warm_n = max(1, int(0.5 * fs))  # ~0.5s warm-start window

    baseline = np.zeros_like(signal)
    for c in range(signal.shape[1]):
        x0 = np.mean(signal[:warm_n, c])
        zi = lfiltic(b, a, [x0])
        baseline[:, c], _ = lfilter(b, a, signal[:, c], zi=zi)
    return signal - baseline


# ── Step 5: Butterworth LPF ─────────────────────────────────
def butterworth_lpf(signal: np.ndarray, fs: float,
                     cutoff=BUTTER_CUTOFF, order=BUTTER_ORDER) -> np.ndarray:
    """CAUSAL application (sosfilt), not filtfilt. This is deliberate: the
    OPi's live inference loop can only ever filter using past samples --
    filtfilt requires the whole signal in both directions, which is
    impossible in a real-time stream. Using the same causal filter here in
    training as the OPi will use live keeps train/inference consistent --
    switching only one side would silently mismatch what the model was
    trained on vs what it sees in deployment.

    Same Butterworth design as before (same order/cutoff) -- only HOW it's
    applied changed, not the filter itself.
    """
    nyq = fs / 2.0
    if cutoff >= nyq:
        # fs too low for the target cutoff -- clip and warn rather than crash
        cutoff = nyq * 0.9
    sos = butter(order, cutoff / nyq, btype="low", output="sos")  # sos: more
    filtered = np.zeros_like(signal)                               # numerically
    for c in range(signal.shape[1]):                               # stable than
        filtered[:, c] = sosfilt(sos, signal[:, c])                 # ba form
    return filtered


# ── Step 6a: detect the real active phase within a trial ────
def detect_active_phase(signal: np.ndarray, fs: float, baseline_sec: float = 1.0,
                        k_std: float = 4.0, min_duration_sec: float = 0.20,
                        prefer: str = "longest", max_duration_sec: float = None):
    """Finds the actual active (motion) region within a trial, using the
    trial's OWN baseline period as the noise-floor reference. Returns
    (onset_sec, offset_sec), or None if nothing crosses the threshold at
    all -- in that case the caller keeps every window unfiltered for that
    trial (same as pre-phase-detection behavior), it is NOT treated as a
    reason to discard the trial.

    prefer="longest" (default, used everywhere in this config) picks the
    longest above-threshold run by MINIMUM duration only. max_duration_sec,
    if given, is applied AFTERWARD as a simple truncation of the selected
    run's offset -- it does not affect which run gets selected in the
    first place, only how far its reported tail extends.
    """
    energy = np.sum(signal ** 2, axis=1)
    n_baseline = max(1, int(baseline_sec * fs))
    baseline = energy[:n_baseline]
    threshold = baseline.mean() + k_std * baseline.std()

    active_mask = energy > threshold
    if not active_mask.any():
        return None

    # Longest contiguous active run -- assumes one dominant event per trial,
    # matching the cue-based protocol (one fall/one bend/one squat, not several)
    diffs = np.diff(np.concatenate(([0], active_mask.astype(int), [0])))
    starts = np.where(diffs == 1)[0]
    ends   = np.where(diffs == -1)[0]
    durations = ends - starts
 
    qualifying = np.where(durations / fs >= min_duration_sec)[0]
    if len(qualifying) == 0:
        return None
 
    if prefer == "earliest":
        best = qualifying[0]
    elif prefer == "peak":
        peak_vals = [energy[starts[i]:ends[i]].max() for i in qualifying]
        best = qualifying[np.argmax(peak_vals)]
    else:
        best = qualifying[np.argmax(durations[qualifying])]  # longest
 
    onset_sec, offset_sec = starts[best] / fs, ends[best] / fs
    if max_duration_sec is not None and (offset_sec - onset_sec) > max_duration_sec:
        offset_sec = onset_sec + max_duration_sec
 
    return onset_sec, offset_sec

def _window_overlap_frac(win_start_sec, win_end_sec, active_span):
    """Fraction of the DETECTED EVENT (not the window) captured by this
    window -- correct regardless of how short the real event is relative
    to the window size."""
    if active_span is None:
        return 1.0  # no detected event (e.g. static trial) -- keep everything
    a0, a1 = active_span
    active_duration = a1 - a0
    if active_duration <= 0:
        return 1.0
    overlap = max(0.0, min(win_end_sec, a1) - max(win_start_sec, a0))
    return overlap / active_duration

# ── Step 6: windowing ───────────────────────────────────────
def make_windows(signal: np.ndarray, fs: float,
                  window_sec=WINDOW_SEC, stride_sec=STRIDE_SEC,
                  target_samples=TARGET_SAMPLES, active_span=None,
                  overlap_threshold=0.5):
    win_len    = int(window_sec * fs)
    stride_len = int(stride_sec * fs)
    windows, kept_count, dropped_count = [], 0, 0
    if win_len < 2 or len(signal) < win_len:
        return windows, 0, 0

    for start in range(0, len(signal) - win_len + 1, stride_len):
        win_start_sec, win_end_sec = start / fs, (start + win_len) / fs
        if _window_overlap_frac(win_start_sec, win_end_sec, active_span) < overlap_threshold:
            dropped_count += 1
            continue

        chunk = signal[start:start + win_len]
        old_idx = np.linspace(0, 1, len(chunk))
        new_idx = np.linspace(0, 1, target_samples)
        resampled = np.zeros((target_samples, chunk.shape[1]))
        for c in range(chunk.shape[1]):
            resampled[:, c] = np.interp(new_idx, old_idx, chunk[:, c])
        windows.append(resampled)
        kept_count += 1
    return windows, kept_count, dropped_count


# ── Per-trial pipeline ──────────────────────────────────────
def process_trial(path: Path, activity: str, verbose=False):
    stage = "load"
    try:
        df = load_trial(path)
        if len(df) < 10:
            print(f"    [WARN] {path.name}: too few valid rows ({len(df)}), skipping")
            return []
        if verbose:
            print(f"      load: {len(df)} rows")

        stage = "interpolate"
        signal, fs, diag = interpolate_trial(df, verbose=verbose)
        if signal is None:
            print(f"    [WARN] {path.name}: interpolation failed, skipping")
            return []

        stage = "quality gate"
        actual_duration = len(signal) / fs
        real_rate = diag["n_real_samples"] / actual_duration if actual_duration > 0 else 0
        if actual_duration > EXPECTED_TRIAL_SEC * 1.5:
            print(f"    [REJECTED] {path.name}: captured duration {actual_duration:.2f}s "
                  f"is {actual_duration/EXPECTED_TRIAL_SEC:.1f}x the expected "
                  f"{EXPECTED_TRIAL_SEC}s trial -- likely burst-delivered backlog packets "
                  f"mixing stale data into this trial (seen in real logs following high "
                  f"packet-loss periods). Skipping.")
            return []
        if real_rate < 30:
            print(f"    [REJECTED] {path.name}: only {real_rate:.1f} real samples/sec "
                  f"({diag['n_real_samples']} real samples over {actual_duration:.2f}s) -- "
                  f"too sparse to trust, most of this window would be fabricated by "
                  f"interpolation rather than measured. Skipping.")
            return []

        stage = "DC removal"
        signal = remove_dc(signal, fs)
        if verbose:
            post_mean = np.abs(signal.mean(axis=0)).max()
            # No longer forced to exactly 0 by construction (EMA high-pass,
            # not a hard mean subtraction) -- small is expected, not ~0.0000
            print(f"      DC removal: max residual mean = {post_mean:.4f} (should be small)")

        stage = "Butterworth filter"
        pre_energy = np.sum(signal ** 2)
        signal = butterworth_lpf(signal, fs)
        post_energy = np.sum(signal ** 2)
        if verbose:
            print(f"      filter: energy {pre_energy:.0f} -> {post_energy:.0f} "
                  f"({100*post_energy/max(pre_energy,1e-9):.1f}% retained)")
        if post_energy > pre_energy * 1.5:
            print(f"    [WARN] {path.name}: filter increased signal energy -- "
                  f"check cutoff/fs, this shouldn't happen for a low-pass filter")

        stage = "phase detection"
        phase_group = CLASS_PHASE_GROUP.get(activity, "sharp")  # unknown class -> safest default
        if phase_group is None:
            active_span = None  # static: genuinely nothing to discard, keep everything
        else:
            params = dict(PHASE_DETECTION_PARAMS[phase_group])
            active_span = detect_active_phase(signal, fs, **params)
        if verbose:
            if active_span:
                print(f"      active phase [{phase_group}]: "
                      f"{active_span[0]:.2f}s - {active_span[1]:.2f}s")
            elif phase_group is None:
                print(f"      active phase [static]: no detection attempted, all windows kept")

        stage = "windowing"
        windows, kept, dropped = make_windows(
            signal, fs, active_span=active_span)
        if not windows:
            if len(signal) < int(WINDOW_SEC * fs):
                print(f"    [WARN] {path.name}: fs={fs:.1f}Hz too low/short for a full "
                      f"{WINDOW_SEC}s window, produced 0 windows")
            else:
                print(f"    [WARN] {path.name}: all {dropped} candidate windows dropped "
                      f"for low overlap with the detected active phase "
                      f"({active_span}) -- check visually, the event may have been "
                      f"missed or mistimed relative to the cue")
        elif verbose:
            print(f"      windowing: {kept} kept, {dropped} dropped (low event overlap)")

        return windows

    except Exception as e:
        print(f"    [ERROR] {path.name} failed at stage '{stage}': {e}")
        return []


# ── Alternate quick-check candidate: handcrafted stats ──────
# NOT fed to the model -- this collapses the time axis, which would
# throw away exactly what the GRU is meant to learn. Kept separate so it
# can be quick-check-compared against the PCA-based representation as one
# of your feature-selection candidates, without touching the (150,k)
# contract the model actually trains on.
def extract_stats_features(window: np.ndarray) -> np.ndarray:
    """window: [150, 56] (post DC-removal + filter). Returns a flattened
    [56*4] vector: mean, variance, energy, kurtosis per subcarrier."""
    from scipy.stats import kurtosis
    mean_   = window.mean(axis=0)
    var_    = window.var(axis=0)
    energy_ = np.sum(window ** 2, axis=0)
    kurt_   = kurtosis(window, axis=0, fisher=True, nan_policy="omit")
    return np.concatenate([mean_, var_, energy_, kurt_])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="dataset/ root (one folder per activity)")
    ap.add_argument("--out", required=True, help="output folder for processed windows")
    ap.add_argument("--k", type=int, default=PCA_K)
    ap.add_argument("--verbose", action="store_true",
                     help="print per-trial, per-stage diagnostics")
    ap.add_argument("--exclude-classes", nargs="*", default=[],
                     help="activity folder names to skip entirely, e.g. "
                          "--exclude-classes fall_sitting")
    args = ap.parse_args()

    data_root = Path(args.data)
    out_root  = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    all_windows, all_labels, all_trial_ids, per_class_counts = [], [], [], {}
    trial_counter = 0

    for activity_dir in sorted(data_root.iterdir()):
        if not activity_dir.is_dir():
            continue
        activity = activity_dir.name
        if activity in args.exclude_classes:
            print(f"[{activity}] SKIPPED (--exclude-classes)")
            continue
        csvs = sorted(activity_dir.glob("*.csv"))
        print(f"[{activity}] {len(csvs)} trial file(s)")
        n_windows = 0
        for csv_path in csvs:
            if args.verbose:
                print(f"    {csv_path.name}:")
            windows = process_trial(csv_path, activity, verbose=args.verbose)
            n_windows += len(windows)
            all_windows.extend(windows)
            all_labels.extend([activity] * len(windows))
            all_trial_ids.extend([trial_counter] * len(windows))  # same trial -> same id
            trial_counter += 1
        per_class_counts[activity] = n_windows
        print(f"    -> {n_windows} windows")

    if not all_windows:
        print("[ERROR] no windows produced -- check dataset path/contents")
        return

    X = np.stack(all_windows)          # [N, 150, 56]
    y = np.array(all_labels)
    trial_ids = np.array(all_trial_ids)
    print(f"\nTotal windows: {X.shape[0]}  shape per window: {X.shape[1:]}")
    print("Class balance:", per_class_counts)

    # ── Shared checkpoint, BEFORE feature selection ─────────
    # This is the canonical input every feature-selection candidate (P1's 3,
    # P2's 3) must fit/transform against -- guarantees everyone compares
    # methods on identical data, not slightly-different re-derivations of it.
    shared_dir = out_root / "shared_filtered"
    shared_dir.mkdir(parents=True, exist_ok=True)
    np.savez(shared_dir / "filtered_windows.npz", X=X, y=y, trial_id=trial_ids)
    print(f"[SAVED] {shared_dir/'filtered_windows.npz'} -- shared input for "
          f"the feature-selection bake-off")

    # ── Step 7: fit PCA once, all classes combined ──────────
    N, T, C = X.shape
    X_flat = X.reshape(N * T, C)       # fit PCA across the subcarrier dimension
    pca = PCA(n_components=args.k)
    X_pca_flat = pca.fit_transform(X_flat)
    X_pca = X_pca_flat.reshape(N, T, args.k)

    explained = pca.explained_variance_ratio_.cumsum()
    print(f"PCA k={args.k}  explained variance (cumulative): {explained[-1]:.3f}")

    # ── Step 8: StandardScaler, fit once ────────────────────
    scaler = StandardScaler()
    X_scaled_flat = scaler.fit_transform(X_pca.reshape(N * T, args.k))
    X_scaled = X_scaled_flat.reshape(N, T, args.k)

    # ── Step 9: shape assertion ─────────────────────────────
    assert X_scaled.shape == (N, TARGET_SAMPLES, args.k), \
        f"shape mismatch: got {X_scaled.shape}, expected ({N},{TARGET_SAMPLES},{args.k})"
    print(f"[OK] output shape assertion passed: {X_scaled.shape}")

    # ── Save ─────────────────────────────────────────────────
    np.savez(out_root / "windows.npz", X=X_scaled, y=y, trial_id=trial_ids)
    try:
        import subprocess
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL
        ).decode().strip()
        git_dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL
        ).decode().strip())
    except Exception:
        git_commit, git_dirty = "unknown (not a git repo, or git unavailable)", None

    with open(out_root / "manifest.json", "w") as f:
        json.dump({
            "git_commit": git_commit,
            "git_dirty_at_run_time": git_dirty,  # True means uncommitted changes existed --
                                                   # this manifest's config may not be fully
                                                   # reproducible from the commit hash alone
            "n_windows": int(N), "window_shape": [TARGET_SAMPLES, args.k],
            "class_counts": per_class_counts,
            "pca_explained_variance": float(explained[-1]),
            "butter_cutoff_hz": BUTTER_CUTOFF, "butter_order": BUTTER_ORDER,
            "dc_ema_tau_sec": DC_EMA_TAU_SEC,
            "expected_trial_sec": EXPECTED_TRIAL_SEC,
            "window_sec": WINDOW_SEC, "stride_sec": STRIDE_SEC,
            "phase_detection_params": PHASE_DETECTION_PARAMS,
            "class_phase_group": CLASS_PHASE_GROUP,
            "exclude_classes": args.exclude_classes,
            "pca_scaler_fit_scope": "FULL DATASET, no train/test split -- "
                "correct for a final production artifact once a version is "
                "locked, but NOT valid for evaluation (leaks test-trial "
                "statistics into the fit). For evaluation, use quick_check.py "
                "against shared_filtered/, which fits PCA/scaler fresh per fold.",
        }, f, indent=2)
    np.savez(out_root / "fitted_transforms.npz",
              pca_components=pca.components_, pca_mean=pca.mean_,
              scaler_mean=scaler.mean_, scaler_scale=scaler.scale_)
    print(f"[SAVED] {out_root/'windows.npz'}, manifest.json, fitted_transforms.npz")
    print(f"  NOTE: PCA/StandardScaler above were fit on the FULL dataset (no split) -- "
          f"appropriate for a final locked artifact, not for evaluation.")
    print(f"\nFor an evaluation-safe (per-fold-fit) sanity check, run:\n"
          f"  python quick_check.py --data {shared_dir}")


if __name__ == "__main__":
    main()