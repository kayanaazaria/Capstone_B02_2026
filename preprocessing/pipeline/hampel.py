"""Causal Hampel despiking and diagnostics for CSI amplitude streams.

The filter is deliberately independent from the rest of preprocessing. It can
be removed without changing interpolation, DC removal, Butterworth filtering,
windowing, labels, or model code.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np


MAD_SCALE = 1.4826


def validate_hampel_settings(window_samples: int, n_sigma: float) -> None:
    if window_samples < 3:
        raise ValueError("Hampel history must contain at least 3 samples")
    if n_sigma <= 0:
        raise ValueError("Hampel --n-sigma must be greater than zero")


def causal_hampel(
    signal: np.ndarray,
    window_samples: int = 7,
    n_sigma: float = 3.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Replace channel outliers using accepted values from prior samples only.

    At time t, the reference contains the observed input samples in
    signal[t-window_samples:t]. The current sample and all future samples are
    excluded, so the algorithm adds no look-ahead delay. Using observed rather
    than recursively replaced history lets the reference adapt to sustained
    real motion and avoids a cascade of replacements after a sharp transition.

    Returns:
        filtered: same shape as signal [time, channels]
        replaced: boolean mask with True for each replaced cell
    """
    validate_hampel_settings(window_samples, n_sigma)
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 2:
        raise ValueError(f"Expected [time, channels], got {signal.shape}")
    if not np.isfinite(signal).all():
        raise ValueError("Hampel input contains NaN or Inf")

    filtered = signal.copy()
    replaced = np.zeros(signal.shape, dtype=bool)
    epsilon = np.finfo(np.float64).eps

    for index in range(window_samples, len(signal)):
        history = signal[index - window_samples:index]
        median = np.median(history, axis=0)
        mad = np.median(np.abs(history - median), axis=0)
        robust_sigma = MAD_SCALE * mad

        # When history is perfectly flat, MAD provides no defensible scale.
        # Leaving that channel untouched is safer than deleting every genuine
        # departure from a flat baseline.
        usable_scale = robust_sigma > epsilon
        outlier = usable_scale & (
            np.abs(signal[index] - median) > n_sigma * robust_sigma
        )
        filtered[index, outlier] = median[outlier]
        replaced[index, outlier] = True

    return filtered, replaced


def longest_true_run(values: np.ndarray) -> int:
    longest = current = 0
    for value in np.asarray(values, dtype=bool):
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return int(longest)


def _energy(values: np.ndarray) -> float:
    return float(np.sum(np.square(values, dtype=np.float64)))


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def summarize_hampel(
    before: np.ndarray,
    after: np.ndarray,
    replaced: np.ndarray,
    fs: float,
    event_interval: tuple[float, float] | None = None,
) -> dict:
    """Summarize how much was changed, including the fall interval if known."""
    before = np.asarray(before, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    replaced = np.asarray(replaced, dtype=bool)
    if before.shape != after.shape or before.shape != replaced.shape:
        raise ValueError("Hampel diagnostic arrays must have identical shapes")

    affected_times = replaced.any(axis=1)
    per_channel_longest_runs = [
        longest_true_run(replaced[:, channel])
        for channel in range(replaced.shape[1])
    ]
    pre_energy = _energy(before)
    post_energy = _energy(after)
    report = {
        "samples": int(before.shape[0]),
        "channels": int(before.shape[1]),
        "sample_rate_hz": float(fs),
        "replaced_cells": int(replaced.sum()),
        "replacement_pct": float(100.0 * replaced.mean()),
        "affected_timepoints": int(affected_times.sum()),
        "affected_timepoint_pct": float(100.0 * affected_times.mean()),
        "longest_affected_timepoint_run": longest_true_run(affected_times),
        "per_channel_replacements": replaced.sum(axis=0).astype(int).tolist(),
        "per_channel_longest_replacement_runs": per_channel_longest_runs,
        "max_consecutive_replacements_one_channel": int(
            max(per_channel_longest_runs, default=0)
        ),
        "pre_hampel_energy": pre_energy,
        "post_hampel_energy": post_energy,
        "energy_retained_pct": float(
            100.0 * post_energy / max(pre_energy, np.finfo(float).eps)
        ),
        "rms_before": _rms(before),
        "rms_after": _rms(after),
        "max_abs_correction": float(np.max(np.abs(after - before))),
        "event": None,
    }

    if event_interval is not None:
        event_start, event_end = event_interval
        time_seconds = np.arange(len(before), dtype=np.float64) / fs
        event_mask = (time_seconds >= event_start) & (time_seconds < event_end)
        outside_mask = ~event_mask
        if event_mask.any():
            event_before = before[event_mask]
            event_after = after[event_mask]
            event_replaced = replaced[event_mask]
            event_pre_energy = _energy(event_before)
            event_post_energy = _energy(event_after)
            outside_rms_before = (
                _rms(before[outside_mask]) if outside_mask.any() else 0.0
            )
            outside_rms_after = (
                _rms(after[outside_mask]) if outside_mask.any() else 0.0
            )
            event_rms_before = _rms(event_before)
            event_rms_after = _rms(event_after)
            contrast_before = event_rms_before / max(
                outside_rms_before, np.finfo(float).eps
            )
            contrast_after = event_rms_after / max(
                outside_rms_after, np.finfo(float).eps
            )
            report["event"] = {
                "start_sec": float(event_start),
                "end_sec": float(event_end),
                "samples": int(event_mask.sum()),
                "replaced_cells": int(event_replaced.sum()),
                "replacement_pct": float(100.0 * event_replaced.mean()),
                "affected_timepoints": int(event_replaced.any(axis=1).sum()),
                "longest_affected_timepoint_run": longest_true_run(
                    event_replaced.any(axis=1)
                ),
                "energy_retained_pct": float(
                    100.0
                    * event_post_energy
                    / max(event_pre_energy, np.finfo(float).eps)
                ),
                "rms_retained_pct": float(
                    100.0
                    * event_rms_after
                    / max(event_rms_before, np.finfo(float).eps)
                ),
                "contrast_before": float(contrast_before),
                "contrast_after": float(contrast_after),
                "contrast_retained_pct": float(
                    100.0
                    * contrast_after
                    / max(contrast_before, np.finfo(float).eps)
                ),
            }

    return report


def read_fall_annotations(
    path: Path,
) -> dict[str, tuple[float, float]]:
    result = {}
    with Path(path).open("r", newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            source = row["source_csv"].replace("\\", "/")
            if not row["fall_start_sec"] or not row["fall_end_sec"]:
                raise ValueError(f"Missing fall interval for {source}")
            start = float(row["fall_start_sec"])
            end = float(row["fall_end_sec"])
            if not 0 <= start < end:
                raise ValueError(f"Invalid fall interval for {source}")
            if source in result:
                raise ValueError(f"Duplicate fall annotation for {source}")
            result[source] = (start, end)
    return result


def aggregate_hampel_reports(reports: list[dict]) -> dict:
    if not reports:
        return {
            "trials": 0,
            "replaced_cells": 0,
            "replacement_pct": 0.0,
            "fall_trials_with_event_diagnostics": 0,
        }

    total_cells = sum(item["samples"] * item["channels"] for item in reports)
    replaced_cells = sum(item["replaced_cells"] for item in reports)
    fall_reports = [item for item in reports if item["event"] is not None]
    result = {
        "trials": len(reports),
        "replaced_cells": int(replaced_cells),
        "replacement_pct": float(100.0 * replaced_cells / max(total_cells, 1)),
        "affected_timepoints": int(
            sum(item["affected_timepoints"] for item in reports)
        ),
        "max_consecutive_affected_timepoints": int(
            max(item["longest_affected_timepoint_run"] for item in reports)
        ),
        "median_energy_retained_pct": float(
            np.median([item["energy_retained_pct"] for item in reports])
        ),
        "fall_trials_with_event_diagnostics": len(fall_reports),
    }
    if fall_reports:
        event_energy = np.asarray(
            [item["event"]["energy_retained_pct"] for item in fall_reports]
        )
        event_contrast = np.asarray(
            [item["event"]["contrast_retained_pct"] for item in fall_reports]
        )
        result.update(
            {
                "median_fall_event_energy_retained_pct": float(
                    np.median(event_energy)
                ),
                "minimum_fall_event_energy_retained_pct": float(
                    np.min(event_energy)
                ),
                "fall_events_below_80pct_energy": int((event_energy < 80).sum()),
                "fall_events_below_90pct_energy": int((event_energy < 90).sum()),
                "fall_events_below_95pct_energy": int((event_energy < 95).sum()),
                "median_fall_event_contrast_retained_pct": float(
                    np.median(event_contrast)
                ),
                "minimum_fall_event_contrast_retained_pct": float(
                    np.min(event_contrast)
                ),
                "fall_events_below_90pct_contrast": int(
                    (event_contrast < 90).sum()
                ),
                "fall_events_below_95pct_contrast": int(
                    (event_contrast < 95).sum()
                ),
            }
        )
    return result
