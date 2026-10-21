#!/usr/bin/env python3
"""Record observed activities using this laptop's clock; no CSI connection needed.

Run ``python offline_activity_marker.py --output observations.csv``.  Type an
activity letter and Enter to start; press Enter again to end.  K marks the
moment of getting up.  Every accepted press is also saved immediately in a
separate ``*.keypresses.csv`` file so interrupted intervals can be reviewed.
"""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path


# Same activity keys and names as csi_extraction/csi_logger_headless.py.
ACTIVITIES = {
    "w": "walk", "b": "bend", "a": "squat_down", "u": "squat_stand",
    "d": "sit_down", "e": "sit_stand", "t": "static",
    "f": "fall_forward", "g": "fall_backward", "h": "fall_sideways",
    "j": "fall_sitting",
}
EVENT_FIELDS = (
    "event_type", "activity", "start_local", "end_local", "start_utc",
    "end_utc", "start_epoch_ms", "end_epoch_ms", "duration_sec",
    "start_marker_id", "end_marker_id",
)
PRESS_FIELDS = (
    "marker_id", "action", "activity", "local_time", "utc_time", "epoch_ms",
    "elapsed_sec", "note",
)


def clock_stamp(session_start_ns: int) -> dict:
    """Capture wall and monotonic clocks at the accepted Enter keypress."""
    wall_ns = time.time_ns()
    mono_ns = time.monotonic_ns()
    utc = datetime.fromtimestamp(wall_ns // 1_000_000_000, tz=timezone.utc)
    utc = utc.replace(microsecond=(wall_ns % 1_000_000_000) // 1_000)
    return {
        "local_time": utc.astimezone().isoformat(timespec="milliseconds"),
        "utc_time": utc.isoformat(timespec="milliseconds"),
        "epoch_ms": wall_ns // 1_000_000,
        "elapsed_sec": round((mono_ns - session_start_ns) / 1e9, 6),
        "monotonic_ns": mono_ns,
    }


class OfflineMarker:
    def __init__(self, output: Path):
        self.output = Path(output)
        self.press_path = self.output.with_name(self.output.stem + ".keypresses.csv")
        if self.output == self.press_path:
            raise ValueError("Event and keypress files must be different")
        if self.output.exists() or self.press_path.exists():
            raise FileExistsError("Refusing to overwrite an existing observation file")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.events_file = self.output.open("x", newline="", encoding="utf-8")
        try:
            self.presses_file = self.press_path.open("x", newline="", encoding="utf-8")
        except BaseException:
            self.events_file.close()
            raise
        self.events = csv.DictWriter(self.events_file, fieldnames=EVENT_FIELDS)
        self.presses = csv.DictWriter(self.presses_file, fieldnames=PRESS_FIELDS)
        self.events.writeheader()
        self.presses.writeheader()
        self.events_file.flush()
        self.presses_file.flush()
        self.session_start_ns = time.monotonic_ns()
        self.active: dict | None = None
        self.marker_id = 0

    def record(self, action: str, activity: str | None, stamp: dict) -> dict:
        if action == "start":
            if activity not in ACTIVITIES.values() or self.active is not None:
                raise ValueError("Start requires a valid activity and no active interval")
        elif action in {"end", "cancel"}:
            if self.active is None:
                raise ValueError("No active interval")
            activity = self.active["activity"]
        elif action == "instant":
            if activity != "got_up":
                raise ValueError("Unknown instant marker")
        else:
            raise ValueError("Unknown action")

        self.marker_id += 1
        press = {
            "marker_id": self.marker_id, "action": action, "activity": activity,
            "local_time": stamp["local_time"], "utc_time": stamp["utc_time"],
            "epoch_ms": stamp["epoch_ms"], "elapsed_sec": stamp["elapsed_sec"],
            "note": "",
        }
        self.presses.writerow(press)
        self.presses_file.flush()
        if action == "start":
            self.active = {**press, "monotonic_ns": stamp["monotonic_ns"]}
        elif action in {"end", "instant"}:
            start = self.active if action == "end" else {
                **press, "monotonic_ns": stamp["monotonic_ns"]}
            self.events.writerow({
                "event_type": "fall" if activity.startswith("fall_") else activity,
                "activity": activity,
                "start_local": start["local_time"], "end_local": press["local_time"],
                "start_utc": start["utc_time"], "end_utc": press["utc_time"],
                "start_epoch_ms": start["epoch_ms"], "end_epoch_ms": press["epoch_ms"],
                "duration_sec": round((stamp["monotonic_ns"] - start["monotonic_ns"]) / 1e9, 6),
                "start_marker_id": start["marker_id"], "end_marker_id": press["marker_id"],
            })
            self.events_file.flush()
            if action == "end":
                self.active = None
        elif action == "cancel":
            self.active = None
        return press

    def close(self) -> None:
        self.events_file.close()
        self.presses_file.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_name = datetime.now().strftime("events_%Y%m%d_%H%M%S.csv")
    parser.add_argument("--output", type=Path,
                        default=Path("offline_observations") / default_name,
                        help="New events CSV; a matching .keypresses.csv is also saved")
    args = parser.parse_args()
    try:
        marker = OfflineMarker(args.output)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot start offline marker: {exc}\n")

    print(f"Events: {marker.output}\nAll keypresses: {marker.press_path}")
    print("This laptop's local clock supplies the timestamps; no Orange Pi connection is used.")
    print("  ".join(f"{key.upper()}={value}" for key, value in ACTIVITIES.items()))
    print("Activity letter + Enter: START; another Enter: END; K + Enter: GOT UP")
    print("C + Enter: cancel unfinished interval; Q + Enter: quit")
    try:
        while True:
            choice = input(f"[{marker.active['activity'] if marker.active else 'idle'}] > ").strip().lower()
            stamp = clock_stamp(marker.session_start_ns)
            if choice == "q":
                break
            if choice == "k":
                action, activity = "instant", "got_up"
            elif choice == "c" and marker.active:
                action, activity = "cancel", None
            elif choice == "" and marker.active:
                action, activity = "end", None
            elif choice in ACTIVITIES and marker.active is None:
                action, activity = "start", ACTIVITIES[choice]
            else:
                print("Choose an activity while idle, Enter while active, K, C, or Q.")
                continue
            press = marker.record(action, activity, stamp)
            print(f"Saved #{press['marker_id']} {action} {press['activity']} at {press['local_time']}")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        if marker.active:
            print(f"Unfinished {marker.active['activity']}: start is in the keypress log, "
                  "but no completed event was written.")
        marker.close()


if __name__ == "__main__":
    main()
