# CSI recording sessions

Keep each real recording in its own session. Do not move or rename the existing
`dataset_opi/` trials. That directory is the original training source, and its
paths are already referenced by preprocessing reports.

Suggested layout:

```text
data_sessions/
  room_a/
    2026-10-11_person_a_continuous_01/
      csi.csv
      events.csv
      session.json
      predictions_seed2026.csv
      event_report_seed2026.json
    2026-10-11_person_a_trials_01/
      trials/walk/csi_walk_001.csv
      trials/fall_forward/csi_fall_001.csv
      session.json
  room_b/...
  room_c/...
```

Use stable, anonymous room and participant IDs in `session.json`; record which
room was used for original training and which rooms are new. The first
continuous recording can be copied into one session as `csi.csv` without
converting it if it already contains `timestamp_us` and `sc_000` through
`sc_055`. The detector also accepts a path outside this directory.

`csi.csv`: existing logger CSV, one row per real CSI packet, with source
timestamps, sequence number, RSSI, and all 56 amplitudes. Keep the original
recording unchanged. `events.csv`: `event_type,start_sec,end_sec,notes`; times
are seconds since the first accepted packet. Add one `fall` row per fall and
mark other activities if known. A continuous session with no falls should
have just the header. `session.json`: copy the example and fill in the setup
facts (room, person, ESP/Orange Pi placement, obstruction, firmware, recording
date). Avoid personally identifying names.

For a new live take, `run_live_esp.py --marker-port ... --marker-events
<session>/events.csv` can create this file from a second laptop's keypresses.
It adds `activity`, packet sequence, timestamp, and marker ID columns, and
writes each keypress to `events.markers.csv` for review. Fall activities are
saved as `event_type=fall`, so `live_continuous.score_events` can read the file
directly. See [`live_continuous/README.md`](../live_continuous/README.md) for
the complete commands and key mapping.

The files in each session directory are local data and ignored by Git. Commit
only deliberately selected reports with anonymous identifiers. Keep training
trials and continuous recordings separate because trials have isolated
activities and interval labels, while continuous recordings preserve idle time,
packet gaps, and false alarms per hour.

## Observe a continuous run from an unconnected laptop

Copy the single `offline_activity_marker.py` file to the observer's laptop. It
uses only Python's standard library and never contacts the Orange Pi. From a
terminal on that laptop, run:

```powershell
python offline_activity_marker.py --output bedroom_take_01_events.csv
```

Type one of the original trial keys (`W/B/A/U/D/E/T/F/G/H/J`) and press Enter
at the activity start. Press Enter again at its end; the duration is not fixed.
`K` then Enter marks the moment the person gets up, separately from the fall
interval. End the fall interval when the fall action ends, then mark getting
up at the agreed observable moment. `C` cancels an unfinished interval and
`Q` quits. The program prints each confirmed marker as it is saved.

The output contains completed intervals with laptop-local ISO timestamps and
UTC timestamps (with timezone offsets), Unix epoch milliseconds, and duration
from a monotonic clock. A companion `bedroom_take_01_events.keypresses.csv`
records each accepted press immediately, including starts left unfinished if
the program stops. Neither file contains CSI sequence numbers or CSI-relative
seconds. Copy both files into the matching session afterward. Set the laptop's
date, time, and timezone correctly before recording. For stronger evidence,
record video and capture a clear, visible timing cue at the start of the take.
Comparing these observations with Orange Pi predictions later still requires
an estimated clock offset or a visible/signal landmark; starting both programs
at roughly the same moment does not establish exact alignment.
