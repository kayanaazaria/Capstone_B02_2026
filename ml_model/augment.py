import numpy as np
import torch
from torch.utils.data import Dataset


def jitter(x, sigma=0.03):
    """Tambah noise Gaussian kecil per channel, meniru CFO/SFO/phase noise."""
    noise = np.random.normal(loc=0.0, scale=sigma, size=x.shape)
    return x + noise


def magnitude_scale(x, sigma=0.1):
    """Skala amplitudo per channel, meniru variasi jarak/ukuran tubuh."""
    scale_factor = np.random.normal(loc=1.0, scale=sigma, size=(1, x.shape[-1]))
    return x * scale_factor


def time_mask(x, max_mask_ratio=0.1):
    """Nolin sebagian kecil timestep berurutan, meniru packet loss."""
    x = x.copy()
    T = x.shape[0]
    mask_len = np.random.randint(1, max(2, int(T * max_mask_ratio)))
    start = np.random.randint(0, T - mask_len)
    x[start:start + mask_len, :] = 0.0
    return x


def time_warp(x, sigma=0.2):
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


def channel_dropout(x, drop_prob=0.05):
    """Nolin beberapa subcarrier secara acak, meniru deep fade."""
    x = x.copy()
    C = x.shape[1]
    mask = np.random.rand(C) >= drop_prob
    x = x * mask[np.newaxis, :]
    return x


def augment_window(x, p=0.5):
    """
    Terapkan augmentasi acak ke satu window (shape [T, C]).
    Tiap teknik punya peluang p buat dipakai, jadi tiap window
    bisa dapat kombinasi augmentasi berbeda-beda tiap epoch.
    """
    if np.random.rand() < p:
        x = jitter(x)
    if np.random.rand() < p:
        x = magnitude_scale(x)
    if np.random.rand() < p * 0.6:
        x = time_mask(x)
    if np.random.rand() < p * 0.4:
        x = time_warp(x)
    if np.random.rand() < p * 0.5:
        x = channel_dropout(x)

    return x


class AugmentedCSIDataset(Dataset):
    """
    Dataset CSI dengan augmentasi on-the-fly (kalau augment=True).
    Augmentasi diterapkan tiap __getitem__ dipanggil, jadi model
    lihat variasi baru tiap epoch, bukan versi hasil augmentasi
    yang sama terus-menerus.
    """

    def __init__(self, X, y, augment=False):
        self.X = X
        self.y = y
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        x = self.X[idx]

        if self.augment:
            x = augment_window(x, p=0.5)

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )