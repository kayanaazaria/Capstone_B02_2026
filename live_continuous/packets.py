"""Packet readers shared by replay and the directly connected ESP serial port."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

CHANNEL_ORDER = tuple(i for i in range(64) if i not in {0, 1, 2, 3, 32, 61, 62, 63})
SC_COLS = tuple(f"sc_{i:03d}" for i in range(56))
CAPTURE_FIELDS = ("timestamp_us", "seq", "rssi", *SC_COLS)


@dataclass(frozen=True)
class Packet:
    timestamp_us: int
    seq: int | None
    rssi: float | None
    amp: np.ndarray


def parse_csi_line(line: str) -> Packet | None:
    """Parse the existing NanoESP CSI_DATA text format (imaginary, real pairs)."""
    if "CSI_DATA" not in line or "[" not in line or "]" not in line:
        return None
    try:
        left, right = line.index("["), line.rindex("]")
        parts = line[:left].rstrip(',"').split(",")
        if len(parts) < 14:
            return None
        raw = np.fromstring(line[left + 1:right], sep=",", dtype=np.float64)
        if raw.size != 128 or not np.isfinite(raw).all():
            return None
        amp = np.hypot(raw[::2], raw[1::2])[list(CHANNEL_ORDER)]
        return Packet(int(parts[9]), int(parts[1]) if parts[1] else None,
                      float(parts[3]) if parts[3] else None, amp)
    except (ValueError, IndexError):
        return None


def read_csv(path: Path) -> Iterator[Packet]:
    """Accept trial CSVs and continuous captures with the logger's sc_000..055 order."""
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"timestamp_us", *SC_COLS}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing CSV columns {sorted(missing)}")
        for row_number, row in enumerate(reader, 2):
            try:
                amp = np.array([float(row[col]) for col in SC_COLS], dtype=np.float64)
                timestamp = int(float(row["timestamp_us"]))
                if not np.isfinite(amp).all():
                    raise ValueError("nonfinite amplitude")
                yield Packet(timestamp, int(float(row["seq"])) if row.get("seq") else None,
                             float(row["rssi"]) if row.get("rssi") else None, amp)
            except (ValueError, TypeError) as exc:
                # Skip incomplete or corrupted trailing rows (common when interrupted by Ctrl+C)
                continue


def capture_row(packet: Packet) -> dict[str, object]:
    return {"timestamp_us": packet.timestamp_us, "seq": packet.seq, "rssi": packet.rssi,
            **{name: float(value) for name, value in zip(SC_COLS, packet.amp)}}


def unwrap_timestamps(packets: Iterator[Packet]) -> Iterator[Packet]:
    """Expand ESP's uint32 microsecond timer across its roughly 71 minute wrap."""
    previous_raw = None
    offset = 0
    for packet in packets:
        raw = packet.timestamp_us
        if previous_raw is not None and raw < previous_raw and previous_raw > 2**31 and raw < 2**31:
            offset += 2**32
        if previous_raw is not None and raw < previous_raw and previous_raw - raw > 1_000_000 and not (previous_raw > 2**31 and raw < 2**31):
            raise ValueError("CSI timestamp jumped backwards; start a new session after ESP reset")
        previous_raw = raw
        yield Packet(raw + offset, packet.seq, packet.rssi, packet.amp)
