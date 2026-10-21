"""On-the-fly, label-preserving augmentation for CNN-GRU training.

Operates on a batch of training windows shaped (Batch, Timesteps, Channels),
already per-channel StandardScaler-scaled, so every strength parameter is in
scaled units. Augmentation is applied ONLY during the training phase, never to
validation or test data. All randomness is drawn from the torch default RNG,
which train_v1.set_seed(training_seed) seeds, so runs stay reproducible.

Each technique is applied independently per window with its own probability,
and is label-preserving (labels are never touched).
"""

from __future__ import annotations

import torch


def _per_window_mask(batch_size: int, prob: float, device) -> torch.Tensor:
    """Boolean mask (B,) selecting which windows to transform this batch."""
    return torch.rand(batch_size, device=device) < prob


def jitter(x: torch.Tensor, prob: float, std: float) -> torch.Tensor:
    """Add Gaussian noise N(0, std) to selected windows (all samples)."""
    if std <= 0 or prob <= 0:
        return x
    mask = _per_window_mask(x.shape[0], prob, x.device)
    if not bool(mask.any()):
        return x
    noise = torch.randn_like(x) * std
    sel = mask.view(-1, 1, 1).to(x.dtype)
    return x + noise * sel


def scaling(x: torch.Tensor, prob: float, sigma: float) -> torch.Tensor:
    """Multiply each selected window by one random factor ~ N(1, sigma)."""
    if sigma <= 0 or prob <= 0:
        return x
    mask = _per_window_mask(x.shape[0], prob, x.device)
    if not bool(mask.any()):
        return x
    factors = 1.0 + torch.randn(x.shape[0], 1, 1, device=x.device) * sigma
    # Unselected windows keep factor 1.0.
    factors = torch.where(mask.view(-1, 1, 1), factors, torch.ones_like(factors))
    return x * factors


def magnitude_warp(
    x: torch.Tensor,
    prob: float,
    sigma: float,
    knots: int,
) -> torch.Tensor:
    """Smooth multiplicative warp along time, per window and per channel.

    A few random knots ~ N(1, sigma) are placed evenly across time and linearly
    interpolated up to all T timesteps, giving a slow non-uniform amplitude
    drift. Each selected window and channel gets its own warp curve.
    """
    if sigma <= 0 or prob <= 0 or knots < 2:
        return x
    b, t, c = x.shape
    mask = _per_window_mask(b, prob, x.device)
    if not bool(mask.any()):
        return x

    # Random knot heights ~ N(1, sigma): (B, knots, C)
    knot_vals = 1.0 + torch.randn(b, knots, c, device=x.device) * sigma

    # Linearly interpolate knots -> T steps along the time axis.
    # Interpolate per (B, C) using 1D interpolation on the time dimension.
    # Reshape to (B*C, 1, knots) for F.interpolate in linear mode.
    knot_curve = knot_vals.permute(0, 2, 1).reshape(b * c, 1, knots)
    warp = torch.nn.functional.interpolate(
        knot_curve, size=t, mode="linear", align_corners=True
    )
    warp = warp.reshape(b, c, t).permute(0, 2, 1)  # (B, T, C)

    # Only transform selected windows.
    warp = torch.where(mask.view(-1, 1, 1), warp, torch.ones_like(warp))
    return x * warp


def time_warp(
    x: torch.Tensor,
    prob: float,
    sigma: float,
    knots: int,
) -> torch.Tensor:
    """Smooth non-uniform warp ALONG TIME (speed up / slow down the window).

    Unlike magnitude_warp (which scales amplitude over time), this warps the
    time axis itself: a random monotonic time-remapping is built from a few
    knots whose spacing varies ~ N(1, sigma), then the window is resampled back
    to its original T timesteps. This exposes the model to the same activity at
    different tempos, so it learns the *shape* of a motion rather than its exact
    duration. This directly targets the walk<->fall confusion: walking is a
    periodic motion at varying cadence, while a fall is a single transient.

    Shared across channels within a window (a window warps in time as a whole),
    label-preserving, applied only to selected windows.
    """
    if sigma <= 0 or prob <= 0 or knots < 2:
        return x
    b, t, c = x.shape
    mask = _per_window_mask(b, prob, x.device)
    if not bool(mask.any()):
        return x

    # Build a monotonic warped time grid per window.
    # Random positive step multipliers at each knot segment, then cumulative
    # sum -> monotonically increasing knot positions, normalized to [0, 1].
    steps = torch.nn.functional.softplus(
        1.0 + torch.randn(b, knots - 1, device=x.device) * sigma
    )  # (B, knots-1), strictly positive so the mapping stays monotonic
    cum = torch.cumsum(steps, dim=1)
    zeros = torch.zeros(b, 1, device=x.device)
    knot_pos = torch.cat([zeros, cum], dim=1)  # (B, knots)
    knot_pos = knot_pos / knot_pos[:, -1:].clamp_min(1e-8)  # normalize to [0,1]

    # Uniform knot locations on the source time axis in [0, 1].
    knot_src = torch.linspace(0.0, 1.0, knots, device=x.device).unsqueeze(0).expand(b, knots)

    # Target sample positions (uniform over output timesteps) in [0, 1].
    tgt = torch.linspace(0.0, 1.0, t, device=x.device)  # (T,)

    # For each window, map each target position through the piecewise-linear
    # warp defined by (knot_src -> knot_pos), giving source positions to sample.
    # searchsorted per window to find the surrounding knots.
    src_pos = torch.empty(b, t, device=x.device)
    for seg in range(knots - 1):
        lo = knot_pos[:, seg:seg + 1]       # (B,1) warped-time start of segment
        hi = knot_pos[:, seg + 1:seg + 2]   # (B,1) warped-time end
        slo = knot_src[:, seg:seg + 1]
        shi = knot_src[:, seg + 1:seg + 2]
        in_seg = (tgt.unsqueeze(0) >= lo) & (tgt.unsqueeze(0) <= hi)
        frac = (tgt.unsqueeze(0) - lo) / (hi - lo).clamp_min(1e-8)
        mapped = slo + frac * (shi - slo)
        src_pos = torch.where(in_seg, mapped, src_pos)

    # Resample x at src_pos along time using grid_sample (linear).
    # grid_sample expects grid in [-1, 1]; treat time as width, add dummy height.
    grid_x = src_pos * 2.0 - 1.0                       # (B, T) in [-1,1]
    grid = torch.stack(
        [grid_x, torch.zeros_like(grid_x)], dim=-1
    ).unsqueeze(1)                                      # (B, 1, T, 2)
    img = x.permute(0, 2, 1).unsqueeze(2)               # (B, C, 1, T)
    warped = torch.nn.functional.grid_sample(
        img, grid, mode="bilinear", padding_mode="border", align_corners=True
    )                                                   # (B, C, 1, T)
    warped = warped.squeeze(2).permute(0, 2, 1)         # (B, T, C)

    return torch.where(mask.view(-1, 1, 1), warped, x)


def augment_batch(x: torch.Tensor, aug_config: dict) -> torch.Tensor:
    """Apply the configured augmentations to a training batch.

    Returns x unchanged if aug_config is falsy or not enabled. Does not modify
    the input tensor in place.
    """
    if not aug_config or not aug_config.get("enabled", False):
        return x

    out = x

    j = aug_config.get("jitter")
    if j:
        out = jitter(out, j.get("prob", 0.0), j.get("std", 0.0))

    s = aug_config.get("scaling")
    if s:
        out = scaling(out, s.get("prob", 0.0), s.get("sigma", 0.0))

    m = aug_config.get("magnitude_warp")
    if m:
        out = magnitude_warp(
            out,
            m.get("prob", 0.0),
            m.get("sigma", 0.0),
            int(m.get("knots", 0)),
        )

    tw = aug_config.get("time_warp")
    if tw:
        out = time_warp(
            out,
            tw.get("prob", 0.0),
            tw.get("sigma", 0.0),
            int(tw.get("knots", 0)),
        )

    return out
