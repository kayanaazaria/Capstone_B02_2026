"""Mark activities from a second laptop during an Orange Pi live capture."""

from __future__ import annotations

import argparse
import json
import socket
import time
from datetime import datetime, timezone

try:
    from .markers import ACTIVITIES, INSTANT_MARKERS
except (ImportError, ValueError):
    from markers import ACTIVITIES, INSTANT_MARKERS


def send_marker(host: str, port: int, action: str, event_type: str | None) -> dict:
    request = {
        "action": action,
        "event_type": event_type,
        "client_utc": datetime.now(timezone.utc).isoformat(),
    }
    started = time.monotonic()
    with socket.create_connection((host, port), timeout=3.0) as connection:
        connection.settimeout(3.0)
        connection.sendall((json.dumps(request) + "\n").encode("utf-8"))
        with connection.makefile("r", encoding="utf-8") as reply:
            response = json.loads(reply.readline())
    response["round_trip_ms"] = round((time.monotonic() - started) * 1000, 1)
    return response


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Orange Pi LAN IP address")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    choices = "  ".join(f"{key.upper()}={value}" for key, value in ACTIVITIES.items())
    print(f"Connected marker target: {args.host}:{args.port}")
    print(choices)
    print("Type an activity letter and Enter to START. Press Enter again to END.")
    print("K + Enter marks GET UP instantly. C + Enter cancels an unfinished activity. Q quits.")
    print("The Orange Pi assigns the CSI time and sequence; the laptop clock is only an audit field.")
    try:
        status = send_marker(args.host, args.port, "status", None)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot reach the Orange Pi marker server: {exc}\n")
    if not status.get("ok"):
        parser.exit(1, f"Marker server rejected status request: {status}\n")
    active = status["active"]
    if active:
        print(f"Resuming unfinished {active}; press Enter to end or C to cancel it.")
    try:
        while True:
            choice = input(f"[{active or 'idle'}] > ").strip().lower()
            if choice == "q":
                break
            if choice == "k":
                action, event_type = "instant", INSTANT_MARKERS["k"]
            elif choice == "c":
                if active is None:
                    print("Nothing to cancel.")
                    continue
                action, event_type = "cancel", active
            elif choice == "" and active is not None:
                action, event_type = "end", active
            elif choice in ACTIVITIES and active is None:
                action, event_type = "start", ACTIVITIES[choice]
            else:
                print("Choose an activity while idle, Enter while active, K for get up, C to cancel, or Q to quit.")
                continue
            try:
                response = send_marker(args.host, args.port, action, event_type)
            except (OSError, ValueError) as exc:
                print(f"Marker was NOT confirmed: {exc}. Check the Orange Pi log before retrying.")
                continue
            if not response.get("ok"):
                print(f"Marker rejected: {response.get('error', response)}")
                continue
            active = response["active"]
            print(f"Saved #{response['marker_id']} {action} {response['event_type']} "
                  f"at CSI t={response['anchor_sec']:.3f}s, seq={response['anchor_seq']}; "
                  f"packet age={response['anchor_age_ms']:.0f}ms, "
                  f"network round trip={response['round_trip_ms']:.0f}ms")
            if response["anchor_age_ms"] > 500:
                print("Warning: CSI anchor was over 0.5 s old; inspect the capture and marker log.")
    except (KeyboardInterrupt, EOFError):
        print()
    if active:
        print(f"Unfinished activity: {active}. Its start remains in the marker log, but no interval was saved.")


if __name__ == "__main__":
    main()
