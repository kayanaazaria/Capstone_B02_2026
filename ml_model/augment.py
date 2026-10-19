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

    return out
