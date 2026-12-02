"""Stateful, causal counterpart of the training preprocessing pipeline."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .packets import Packet


def butter4_sos(fs_hz: float, cutoff_hz: float = 10.0) -> np.ndarray:
    """Bilinear-transform fourth order Butterworth as two normalized biquads.

    This requires NumPy alone on the 32-bit Orange Pi. Section order matches
    scipy.signal.butter(4, cutoff, fs=fs, output='sos').
    """
    if not 0 < cutoff_hz < fs_hz / 2:
        raise ValueError(
            f"Butterworth cutoff {cutoff_hz:g} Hz must be below Nyquist; "
            f"measured fs={fs_hz:.2f} Hz"
        )
    k = np.tan(np.pi * cutoff_hz / fs_hz)
    sections = []
    for q in (0.541196100146197, 1.3065629648763766):
        norm = 1.0 / (1.0 + k / q + k * k)
        sections.append([k * k * norm, 2 * k * k * norm, k * k * norm,
                         1.0, 2 * (k * k - 1) * norm,
                         (1 - k / q + k * k) * norm])
    return np.array(sections, dtype=np.float64)


@dataclass
class Window:
    start_us: int
    end_us: int
    values: np.ndarray
    valid: bool
    reason: str
    real_rate_hz: float
    max_gap_sec: float
    mean_rssi: float | None


class StreamPreprocessor:
    """Interpolate on packet timestamps, then apply EMA, LPF and sliding windows.

    A packet is processed once. No timer adds repeated readings. Invalid
    windows are emitted for observability but must never trigger an alarm.
    """

    def __init__(self, fs_hz: float | None = None, startup_sec: float = 2.0,
                 min_rate_hz: float = 30.0, max_gap_sec: float = 0.15,
                 norm_mode: str = "none", a_ref: float = 20.0,
                 butter_cutoff_hz: float = 10.0):
        self.fs_hz = fs_hz
        self.startup_sec = startup_sec
        self.min_rate_hz = min_rate_hz
        self.allowed_gap_sec = max_gap_sec
        self.norm_mode = norm_mode
        self.a_ref = float(a_ref)
        self.butter_cutoff_hz = float(butter_cutoff_hz)
        self.startup: list[Packet] = []
        self.previous: Packet | None = None
        self.origin_us: int | None = None
        self.next_grid = 0
        self.warm: list[np.ndarray] = []
        self.baseline: np.ndarray | None = None
        self.init_baseline: np.ndarray | None = None
        self.sos: np.ndarray | None = None
        self.sos_state = np.zeros((2, 2, 56), dtype=np.float64)
        self.values: deque[np.ndarray] = deque()
        self.grid_count = 0
        self.recent_packets: deque[Packet] = deque()
        self.recent_gaps: deque[tuple[int, float]] = deque()
        self.rejected_packets = 0
        if fs_hz is not None:
            self._initialize_rate(fs_hz)

    def _initialize_rate(self, fs_hz: float) -> None:
        if fs_hz < 21 or fs_hz > 1000:
            raise ValueError(f"Implausible CSI packet rate: {fs_hz:g} Hz")
        self.fs_hz = fs_hz
        self.dt_us = 1e6 / fs_hz
        self.win_len = int(1.5 * fs_hz)
        self.stride_len = int(0.25 * fs_hz)
        self.warm_len = max(1, int(0.5 * fs_hz))
        if self.win_len < 2 or self.stride_len < 1:
            raise ValueError("Packet rate cannot support the selected window")
        self.values = deque(maxlen=self.win_len)
        self.sos = butter4_sos(fs_hz, self.butter_cutoff_hz)

    def push(self, packet: Packet) -> list[Window]:
        if packet.amp.shape != (56,) or not np.isfinite(packet.amp).all():
            self.rejected_packets += 1
            return []
        if self.fs_hz is None:
            if self.startup and packet.timestamp_us <= self.startup[-1].timestamp_us:
                self.rejected_packets += 1
                return []
            self.startup.append(packet)
            if (packet.timestamp_us - self.startup[0].timestamp_us) < self.startup_sec * 1e6:
                return []
            intervals = np.diff([p.timestamp_us for p in self.startup])
            self._initialize_rate(1e6 / float(np.median(intervals)))
            buffered, self.startup = self.startup, []
            result: list[Window] = []
            for stored in buffered:
                result.extend(self._push_ready(stored))
            return result
        return self._push_ready(packet)

    def _push_ready(self, packet: Packet) -> list[Window]:
        if self.previous is None:
            self.previous = packet
            self.origin_us = packet.timestamp_us
            self.recent_packets.append(packet)
            return []
        prev = self.previous
        if packet.timestamp_us <= prev.timestamp_us:
            self.rejected_packets += 1
            return []
        # A long outage creates no trustworthy interpolated movement. Restart
        # baseline/filter/window state instead of manufacturing seconds of CSI.
        if packet.timestamp_us - prev.timestamp_us > 1_000_000:
            fixed_rate = self.fs_hz
            rejected = self.rejected_packets + 1
            self.__init__(fs_hz=fixed_rate, startup_sec=self.startup_sec,
                          min_rate_hz=self.min_rate_hz, max_gap_sec=self.allowed_gap_sec,
                          norm_mode=self.norm_mode, a_ref=self.a_ref,
                          butter_cutoff_hz=self.butter_cutoff_hz)
            self.rejected_packets = rejected
            self.previous = packet
            self.origin_us = packet.timestamp_us
            self.recent_packets.append(packet)
            return []
        self.previous = packet
        gap = (packet.timestamp_us - prev.timestamp_us) / 1e6
        self.recent_packets.append(packet)
        self.recent_gaps.append((packet.timestamp_us, gap))
        result: list[Window] = []
        # Match np.arange(t0, t_last, dt): the latest packet is the right
        # interpolation bracket; it does not create an extrapolated grid row.
        while self.origin_us + self.next_grid * self.dt_us < packet.timestamp_us - 1e-7:
            grid_us = self.origin_us + self.next_grid * self.dt_us
            fraction = (grid_us - prev.timestamp_us) / (packet.timestamp_us - prev.timestamp_us)
            sample = prev.amp + fraction * (packet.amp - prev.amp)
            self.next_grid += 1
            result.extend(self._filter_sample(sample, grid_us))
        return result

    def _filter_sample(self, sample: np.ndarray, grid_us: float) -> list[Window]:
        if self.baseline is None:
            self.warm.append(sample)
            if len(self.warm) < self.warm_len:
                return []
            self.baseline = np.mean(self.warm, axis=0)
            self.init_baseline = self.baseline.copy()
            result: list[Window] = []
            for index, buffered in enumerate(self.warm):
                time_us = self.origin_us + index * self.dt_us
                result.extend(self._filtered(buffered, time_us))
            self.warm.clear()
            return result
        return self._filtered(sample, grid_us)

    def _filtered(self, sample: np.ndarray, grid_us: float) -> list[Window]:
        alpha = 1.0 / (self.fs_hz * 3.0)
        self.baseline = alpha * sample + (1 - alpha) * self.baseline
        diff = sample - self.baseline
        if self.norm_mode == "running_global":
            scale = max(float(np.mean(self.baseline)), 1.0)
            y = diff * (self.a_ref / scale)
        elif self.norm_mode == "startup_global":
            scale = max(float(np.mean(self.init_baseline)), 1.0)
            y = diff * (self.a_ref / scale)
        elif self.norm_mode == "per_subcarrier":
            scale = np.maximum(self.baseline, 2.0)
            y = diff * (self.a_ref / scale)
        else:
            y = diff
        for section, state in zip(self.sos, self.sos_state):
            # Direct form II transposed, same zero initial state as sosfilt.
            out = section[0] * y + state[0]
            state[0] = section[1] * y - section[4] * out + state[1]
            state[1] = section[2] * y - section[5] * out
            y = out
        self.values.append(y.copy())
        self.grid_count += 1
        if self.grid_count < self.win_len or (self.grid_count - self.win_len) % self.stride_len:
            return []
        end_us = int(round(grid_us))
        start_us = int(round(grid_us - (self.win_len - 1) * self.dt_us))
        # Keep packet and gap stats covering the full window. The left
        # interpolation bracket can fall just before its first grid sample.
        while len(self.recent_packets) > 1 and self.recent_packets[1].timestamp_us < start_us:
            self.recent_packets.popleft()
        while self.recent_gaps and self.recent_gaps[0][0] < start_us:
            self.recent_gaps.popleft()
        observed = [p for p in self.recent_packets if start_us <= p.timestamp_us <= end_us]
        rate = len(observed) / 1.5
        max_gap = max((gap for _, gap in self.recent_gaps), default=0.0)
        valid = rate >= self.min_rate_hz and max_gap <= self.allowed_gap_sec
        reason = "ok" if valid else ("packet_rate" if rate < self.min_rate_hz else "packet_gap")
        rssi = [p.rssi for p in observed if p.rssi is not None]
        source = np.asarray(self.values)
        if self.win_len == 150:
            window = source.copy()
        else:
            positions = np.linspace(0, self.win_len - 1, 150)
            lo = np.floor(positions).astype(int)
            hi = np.ceil(positions).astype(int)
            window = source[lo] * (1 - (positions - lo))[:, None] + source[hi] * (positions - lo)[:, None]
        return [Window(start_us, end_us, window, valid, reason, rate, max_gap,
                       float(np.mean(rssi)) if rssi else None)]
