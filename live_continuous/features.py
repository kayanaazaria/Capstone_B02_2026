"""Shared SVM feature extraction for a single [150, 56] CSI window.

Pure NumPy so the Orange Pi needs neither scipy nor scikit-learn. The exact
same function must run at training time (to fit the SVM and its scaler) and at
inference time (on the Pi), otherwise the deployed model sees a different
feature distribution than it was trained on. Keep this file the single source
of truth for the feature definition and never fork a second copy.

Input contract: an unscaled window of shape (150, 56), identical to what
``live_continuous.stream.StreamPreprocessor`` emits and what the CNN-GRU
consumes. The window is already causal-EMA baselined and 10 Hz low-pass
filtered; these features summarise that filtered window per subcarrier.

Output: a 1-D float64 feature vector. Its length is fixed by FEATURE_NAMES so
training and runtime can assert they agree.

Feature design
--------------
Two families of per-subcarrier statistics, both reduced over the 150-sample
time axis:

* AMPLITUDE statistics summarise the level/spread of a subcarrier over the
  window (mean, std, min, max, ptp, mad, energy, abs_mean). These were the
  original feature set.
* TEMPORAL/DYNAMICS statistics summarise HOW the subcarrier changes through
  the window. A fall is a temporal event -- a sharp burst of motion followed by
  stillness -- so two windows with near-identical amplitude statistics (e.g. a
  fall vs. sitting down quickly) can still be separated by the shape of their
  motion in time. The amplitude-only set threw this information away, which
  capped SVM precision; these features restore it:
    - diff_mean_abs / diff_std : magnitude and variability of the sample-to-
      sample change (velocity of the signal).
    - diff_max_abs            : the single largest jump (impact spike).
    - energy_ratio_late       : fraction of squared-change energy in the second
      half of the window (a fall front-loads motion then goes still, so this
      is low; steady walking spreads it out, so this is ~0.5).
    - peak_pos                : normalised time index (0..1) of the largest
      absolute deviation from the window mean -- WHERE the burst happens.
    - zero_cross_rate         : rate the mean-centred signal crosses zero -- high
      for oscillatory motion (walking), low for a single transient (fall).

All computations are pure NumPy reductions over the time axis, deterministic,
and cheap enough for the Pi at the 0.25 s stride.
"""

from __future__ import annotations

import numpy as np

WINDOW_SHAPE = (150, 56)

# Per-channel statistics. For 56 subcarriers each produces one value, so the
# full vector length is 56 * len(_PER_CHANNEL_STATS). Order is fixed and must
# never be reordered once a model has been exported against it.
_PER_CHANNEL_STATS = (
    # --- amplitude / level statistics (original set) ---
    "mean",
    "std",
    "min",
    "max",
    "ptp",             # peak-to-peak (max - min)
    "mad",             # mean absolute deviation from the per-channel mean
    "energy",          # mean of squared samples
    "abs_mean",        # mean of absolute samples
    # --- temporal / dynamics statistics (motion shape in time) ---
    "diff_mean_abs",   # mean |x[t]-x[t-1]|  (average signal velocity)
    "diff_std",        # std of x[t]-x[t-1]   (variability of velocity)
    "diff_max_abs",    # max |x[t]-x[t-1]|   (largest single jump / impact)
    "energy_ratio_late",  # share of change-energy in the window's 2nd half
    "peak_pos",        # normalised time (0..1) of max |x - mean|
    "zero_cross_rate",  # zero-crossing rate of the mean-centred signal
)


def _build_feature_names() -> tuple[str, ...]:
    names = []
    for channel in range(WINDOW_SHAPE[1]):
        for stat in _PER_CHANNEL_STATS:
            names.append(f"sc{channel:03d}_{stat}")
    return tuple(names)


FEATURE_NAMES = _build_feature_names()
FEATURE_COUNT = len(FEATURE_NAMES)

# Index in the time axis that splits the window into first/second half, used by
# the energy_ratio_late feature. 150 -> 75.
_HALF = WINDOW_SHAPE[0] // 2
# Small constant so energy ratios stay finite when a subcarrier is perfectly
# flat (no change energy at all).
_EPS = 1e-12


def extract_features(window: np.ndarray) -> np.ndarray:
    """Map one unscaled [150, 56] window to a fixed-length feature vector.

    The computation is vectorised across the 56 subcarriers so a window costs a
    handful of NumPy reductions, cheap enough for the Pi at the 0.25 s stride.
    """
    array = np.asarray(window, dtype=np.float64)
    if array.shape != WINDOW_SHAPE:
        raise ValueError(f"Expected window {WINDOW_SHAPE}; got {array.shape}")

    # array is (time, channel); reduce over the time axis (axis=0) per channel.
    mean = array.mean(axis=0)
    std = array.std(axis=0)
    minimum = array.min(axis=0)
    maximum = array.max(axis=0)
    ptp = maximum - minimum
    centred = array - mean
    mad = np.abs(centred).mean(axis=0)
    energy = np.square(array).mean(axis=0)
    abs_mean = np.abs(array).mean(axis=0)

    # --- temporal dynamics ---------------------------------------------------
    diff = np.diff(array, axis=0)                  # (149, 56) sample-to-sample change
    abs_diff = np.abs(diff)
    diff_mean_abs = abs_diff.mean(axis=0)
    diff_std = diff.std(axis=0)
    diff_max_abs = abs_diff.max(axis=0)

    # Share of squared-change energy in the second half of the window. diff has
    # 149 rows; split at _HALF so early vs. late motion is comparable per call.
    sq_diff = np.square(diff)
    total_change = sq_diff.sum(axis=0) + _EPS
    late_change = sq_diff[_HALF:].sum(axis=0)
    energy_ratio_late = late_change / total_change

    # Normalised time index of the largest absolute deviation from the mean.
    peak_pos = np.argmax(np.abs(centred), axis=0).astype(np.float64) / (WINDOW_SHAPE[0] - 1)

    # Zero-crossing rate of the mean-centred signal: how often successive
    # samples sit on opposite sides of the mean, normalised to [0, 1].
    signs = np.signbit(centred)
    zero_cross_rate = (signs[1:] != signs[:-1]).sum(axis=0).astype(np.float64) / (WINDOW_SHAPE[0] - 1)

    # Stack as (channel, stat) then flatten so the layout matches FEATURE_NAMES
    # (channel-major: all stats of sc000, then sc001, ...). Order MUST match
    # _PER_CHANNEL_STATS.
    stacked = np.stack(
        [
            mean, std, minimum, maximum, ptp, mad, energy, abs_mean,
            diff_mean_abs, diff_std, diff_max_abs,
            energy_ratio_late, peak_pos, zero_cross_rate,
        ],
        axis=1,
    )
    features = stacked.reshape(-1)

    if features.shape[0] != FEATURE_COUNT:
        raise ValueError(
            f"Feature vector length {features.shape[0]} != expected {FEATURE_COUNT}"
        )
    return features


def extract_features_batch(windows: np.ndarray) -> np.ndarray:
    """Vectorised features for a batch of windows shaped (N, 150, 56).

    Used by the training/export script; returns (N, FEATURE_COUNT). Must stay
    numerically identical to ``extract_features`` applied row-by-row.
    """
    array = np.asarray(windows, dtype=np.float64)
    if array.ndim != 3 or array.shape[1:] != WINDOW_SHAPE:
        raise ValueError(f"Expected batch (N, 150, 56); got {array.shape}")

    # Reduce over the time axis (axis=1); each stat is (N, 56).
    mean = array.mean(axis=1)
    std = array.std(axis=1)
    minimum = array.min(axis=1)
    maximum = array.max(axis=1)
    ptp = maximum - minimum
    centred = array - mean[:, None, :]
    mad = np.abs(centred).mean(axis=1)
    energy = np.square(array).mean(axis=1)
    abs_mean = np.abs(array).mean(axis=1)

    # --- temporal dynamics ---------------------------------------------------
    diff = np.diff(array, axis=1)                  # (N, 149, 56)
    abs_diff = np.abs(diff)
    diff_mean_abs = abs_diff.mean(axis=1)
    diff_std = diff.std(axis=1)
    diff_max_abs = abs_diff.max(axis=1)

    sq_diff = np.square(diff)
    total_change = sq_diff.sum(axis=1) + _EPS
    late_change = sq_diff[:, _HALF:].sum(axis=1)
    energy_ratio_late = late_change / total_change

    peak_pos = np.argmax(np.abs(centred), axis=1).astype(np.float64) / (WINDOW_SHAPE[0] - 1)

    signs = np.signbit(centred)
    zero_cross_rate = (signs[:, 1:] != signs[:, :-1]).sum(axis=1).astype(np.float64) / (WINDOW_SHAPE[0] - 1)

    # Each stat is (N, 56); stack to (N, 56, 14) then flatten channel-major.
    stacked = np.stack(
        [
            mean, std, minimum, maximum, ptp, mad, energy, abs_mean,
            diff_mean_abs, diff_std, diff_max_abs,
            energy_ratio_late, peak_pos, zero_cross_rate,
        ],
        axis=2,
    )
    features = stacked.reshape(array.shape[0], -1)

    if features.shape[1] != FEATURE_COUNT:
        raise ValueError(
            f"Batch feature width {features.shape[1]} != expected {FEATURE_COUNT}"
        )
    return features
