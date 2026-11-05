"""Network activity markers anchored to the live detector's CSI packets.

The marker client runs on a second computer.  All times used for evaluation
are assigned here, on the detector computer, from the same packet stream that
produces the prediction CSV.  The client's wall clock is only audit metadata.
"""

from __future__ import annotations

import csv
import json
import socketserver
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ACTIVITIES = {
    "w": "walk", "b": "bend", "a": "squat_down", "u": "squat_stand",
    "d": "sit_down", "e": "sit_stand", "t": "static",
    "f": "fall_forward", "g": "fall_backward", "h": "fall_sideways",
    "j": "fall_sitting",
}
INSTANT_MARKERS = {"k": "got_up"}
MARKER_FIELDS = (
    "marker_id", "action", "event_type", "start_sec", "anchor_sec",
    "anchor_timestamp_us", "anchor_seq", "anchor_age_ms", "server_utc",
    "client_utc", "note",
)
EVENT_FIELDS = (
    "event_type", "activity", "start_sec", "end_sec", "notes", "start_seq", "end_seq",
    "start_timestamp_us", "end_timestamp_us", "start_marker_id", "end_marker_id",
    "start_anchor_age_ms", "end_anchor_age_ms",
)


class MarkerRecorder:
    """Serialize markers and complete intervals with the live CSI time origin."""

    def __init__(self, events_path: Path, markers_path: Path):
        self.lock = threading.Lock()
        self.events_path = Path(events_path)
        self.markers_path = Path(markers_path)
        if self.events_path == self.markers_path:
            raise ValueError("events and marker log must use different files")
        for path in (self.events_path, self.markers_path):
            if path.exists():
                raise FileExistsError(f"Refusing to overwrite an existing marker file: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
        self.events_file = self.events_path.open("x", newline="", encoding="utf-8")
        try:
            self.markers_file = self.markers_path.open("x", newline="", encoding="utf-8")
        except BaseException:
            self.events_file.close()
            raise
        self.events_writer = csv.DictWriter(self.events_file, fieldnames=EVENT_FIELDS)
        self.markers_writer = csv.DictWriter(self.markers_file, fieldnames=MARKER_FIELDS)
        self.events_writer.writeheader()
        self.markers_writer.writeheader()
        self.events_file.flush()
        self.markers_file.flush()
        self.origin_us: int | None = None
        self.latest: tuple[int, int | None, int] | None = None
        self.active: dict[str, Any] | None = None
        self.marker_id = 0

    def update_packet(self, timestamp_us: int, seq: int | None) -> None:
        """Call after unwrapping, for each packet consumed by live inference."""
        with self.lock:
            if self.origin_us is None:
                self.origin_us = timestamp_us
            self.latest = (timestamp_us, seq, time.monotonic_ns())

    def mark(self, request: dict[str, Any]) -> dict[str, Any]:
        received_ns = time.monotonic_ns()
        if not isinstance(request, dict):
            return {"ok": False, "error": "Request must be a JSON object"}
        action = request.get("action")
        event_type = request.get("event_type")
        if action not in {"start", "end", "instant", "cancel", "status"}:
            return {"ok": False, "error": "action must be start, end, instant, cancel, or status"}
        if action == "instant" and event_type not in INSTANT_MARKERS.values():
            return {"ok": False, "error": "unknown instant marker"}
        if action == "start" and event_type not in ACTIVITIES.values():
            return {"ok": False, "error": "unknown activity"}
        if action in {"end", "cancel"} and event_type is not None and event_type not in ACTIVITIES.values():
            return {"ok": False, "error": "unknown activity"}
        client_utc = str(request.get("client_utc", ""))[:80]
        note = str(request.get("note", ""))[:200]
        with self.lock:
            if action == "status":
                return {"ok": True, "active": self.active["event_type"] if self.active else None,
                        "anchor_sec": (self.latest[0] - self.origin_us) / 1e6
                        if self.latest is not None and self.origin_us is not None else None}
            if self.latest is None or self.origin_us is None:
                return {"ok": False, "error": "No CSI packet has reached the detector yet"}
            if action == "start" and self.active is not None:
                return {"ok": False, "error": f"Finish {self.active['event_type']} first"}
            if action in {"end", "cancel"} and self.active is None:
                return {"ok": False, "error": "No activity is active"}
            if action in {"end", "cancel"} and event_type not in (None, self.active["event_type"]):
                return {"ok": False, "error": f"Active activity is {self.active['event_type']}"}
            timestamp_us, seq, packet_ns = self.latest
            anchor_sec = (timestamp_us - self.origin_us) / 1e6
            if action == "end" and anchor_sec <= self.active["anchor_sec"]:
                return {"ok": False, "error": "Wait for a later CSI packet before ending"}
            self.marker_id += 1
            row = {
                "marker_id": self.marker_id,
                "action": action,
                "event_type": self.active["event_type"] if action in {"end", "cancel"} else event_type,
                "start_sec": self.active["anchor_sec"] if action in {"end", "cancel"} else "",
                "anchor_sec": round(anchor_sec, 6),
                "anchor_timestamp_us": timestamp_us,
                "anchor_seq": "" if seq is None else seq,
                "anchor_age_ms": round(max(0, received_ns - packet_ns) / 1e6, 3),
                "server_utc": datetime.now(timezone.utc).isoformat(),
                "client_utc": client_utc,
                "note": note,
            }
            self.markers_writer.writerow(row)
            self.markers_file.flush()
            if action == "start":
                self.active = row
            elif action == "end":
                start = self.active
                activity = start["event_type"]
                self.events_writer.writerow({
                    "event_type": "fall" if activity.startswith("fall_") else activity,
                    "activity": activity,
                    "start_sec": start["anchor_sec"], "end_sec": row["anchor_sec"],
                    "notes": note,
                    "start_seq": start["anchor_seq"], "end_seq": row["anchor_seq"],
                    "start_timestamp_us": start["anchor_timestamp_us"],
                    "end_timestamp_us": row["anchor_timestamp_us"],
                    "start_marker_id": start["marker_id"], "end_marker_id": row["marker_id"],
                    "start_anchor_age_ms": start["anchor_age_ms"],
                    "end_anchor_age_ms": row["anchor_age_ms"],
                })
                self.events_file.flush()
                self.active = None
            elif action == "cancel":
                self.active = None
            else:
                self.events_writer.writerow({
                    "event_type": event_type,
                    "activity": event_type,
                    "start_sec": row["anchor_sec"], "end_sec": row["anchor_sec"],
                    "notes": note,
                    "start_seq": row["anchor_seq"], "end_seq": row["anchor_seq"],
                    "start_timestamp_us": row["anchor_timestamp_us"],
                    "end_timestamp_us": row["anchor_timestamp_us"],
                    "start_marker_id": row["marker_id"], "end_marker_id": row["marker_id"],
                    "start_anchor_age_ms": row["anchor_age_ms"],
                    "end_anchor_age_ms": row["anchor_age_ms"],
                })
                self.events_file.flush()
            return {
                "ok": True, "marker_id": self.marker_id, "action": action,
                "event_type": row["event_type"], "anchor_sec": row["anchor_sec"],
                "anchor_timestamp_us": timestamp_us, "anchor_seq": seq,
                "anchor_age_ms": row["anchor_age_ms"],
                "active": self.active["event_type"] if self.active else None,
            }

    def close(self) -> None:
        with self.lock:
            self.markers_file.close()
            self.events_file.close()


class _MarkerHandler(socketserver.StreamRequestHandler):
    def handle(self) -> None:
        try:
            line = self.rfile.readline(4097)
            if not line or len(line) > 4096:
                response = {"ok": False, "error": "Request too large or empty"}
            else:
                request = json.loads(line)
                response = self.server.recorder.mark(request)
        except (ValueError, TypeError, UnicodeError) as exc:
            response = {"ok": False, "error": f"Invalid request: {exc}"}
        self.wfile.write((json.dumps(response) + "\n").encode("utf-8"))


class MarkerServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, host: str, port: int, recorder: MarkerRecorder):
        super().__init__((host, port), _MarkerHandler)
        self.recorder = recorder

    def start(self) -> None:
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.1},
                         daemon=True, name="csi-marker-server").start()
