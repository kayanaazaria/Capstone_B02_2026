import numpy as np
import torch
from torch.utils.data import Dataset


def jitter(x, sigma=0.02):
    """Tambah noise Gaussian kecil per channel, meniru CFO/SFO/phase noise."""
    noise = np.random.normal(loc=0.0, scale=sigma, size=x.shape)
    return x + noise


def magnitude_scale(x, sigma=0.08):
    """Skala amplitudo per channel, meniru variasi jarak/ukuran tubuh."""
    scale_factor = np.random.normal(loc=1.0, scale=sigma, size=(1, x.shape[-1]))
    return x * scale_factor


def _find_impact_region(x, guard_ratio=0.15):
    """
    Cari timestep dengan energi tertinggi (diasumsikan momen impact),
    lalu kembalikan rentang [lo, hi) yang harus dihindari oleh time_mask
    supaya sinyal penentu kelas fall tidak ikut terhapus.
    """
    energy = np.sum(x ** 2, axis=1)
    peak_idx = int(np.argmax(energy))
    T = x.shape[0]
    guard_len = max(1, int(T * guard_ratio))
    lo = max(0, peak_idx - guard_len)
    hi = min(T, peak_idx + guard_len)
    return lo, hi


def time_mask(x, max_mask_ratio=0.08, protect_impact=True):
    """
    Nolin sebagian kecil timestep berurutan, meniru packet loss.
    Kalau protect_impact=True, area di sekitar puncak energi dihindari.
    """
    x = x.copy()
    T = x.shape[0]
    mask_len = np.random.randint(1, max(2, int(T * max_mask_ratio)))

    if protect_impact:
        lo, hi = _find_impact_region(x)
        valid_starts = [
            s for s in range(0, T - mask_len)
            if s + mask_len <= lo or s >= hi
        ]
        if not valid_starts:
            return x  # tidak ada posisi aman, lewati masking
        start = np.random.choice(valid_starts)
    else:
        start = np.random.randint(0, T - mask_len)

    x[start:start + mask_len, :] = 0.0
    return x


def time_warp(x, sigma=0.1):
    """Regangin/mampetin sumbu waktu, meniru variasi kecepatan gerak."""
    T = x.shape[0]
    orig_steps = np.arange(T)

    warp_steps = np.linspace(0, T - 1, num=5)
    random_offsets = np.random.normal(loc=0.0, scale=sigma * T / 5, size=5)
    warp_steps_new = np.clip(warp_steps + random_offsets, 0, T - 1)
    warp_steps_new = np.sort(warp_steps_new)

    new_index = np.interp(orig_steps, warp_steps, warp_steps_new)

    x_warped = np.zeros_like(x)
    for c in range(x.shape[1]):
        x_warped[:, c] = np.interp(new_index, orig_steps, x[:, c])

    return x_warped


def channel_dropout(x, drop_prob=0.03):
    """Nolin beberapa subcarrier secara acak, meniru deep fade."""
    x = x.copy()
    C = x.shape[1]
    mask = np.random.rand(C) >= drop_prob
    x = x * mask[np.newaxis, :]
    return x


def augment_window(x, label=None, p=0.5):
    """
    Terapkan augmentasi acak ke satu window (shape [T, C]).
    Kalau label == 1 (fall), time_mask & time_warp diberi peluang lebih
    kecil dan lebih hati-hati (protect_impact), karena keduanya paling
    berisiko menghapus/menggeser momen impact yang jadi ciri khas fall.
    """
    is_fall = (label is not None) and (label == 1)

    if np.random.rand() < p:
        x = jitter(x)
    if np.random.rand() < p:
        x = magnitude_scale(x)

    time_mask_p = p * 0.3 if is_fall else p * 0.6
    if np.random.rand() < time_mask_p:
        x = time_mask(x, protect_impact=is_fall)

    time_warp_p = p * 0.15 if is_fall else p * 0.4
    if np.random.rand() < time_warp_p:
        x = time_warp(x, sigma=0.1 if is_fall else 0.2)

    if np.random.rand() < p * 0.5:
        x = channel_dropout(x)

    return x


class AugmentedCSIDataset(Dataset):
    """
    Dataset CSI dengan augmentasi on-the-fly (kalau augment=True).
    Label window diteruskan ke augment_window supaya kekuatan augmentasi
    bisa disesuaikan (window fall diperlakukan lebih hati-hati).
    """

    def __init__(self, X, y, augment=False):
        self.X = X
        self.y = y
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]

        if self.augment:
            x = augment_window(x, label=y, p=0.5)

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
        )