# Continuous 10 Hz CSI fall detector

This is the provisional live counterpart of the selected `kay-2sec` baseline:
manual interval labels, fall if a window overlaps a marked fall by at least
0.5 s (partial overlaps under 0.5 s excluded from training), all 56 amplitudes,
causal EMA baseline removal (tau 3 s), fourth order causal Butterworth 10 Hz,
1.5 s windows, 0.25 s stride, 150 samples, the training fold's `StandardScaler`,
and the one layer, unidirectional CNN-GRU. The exported default is training
seed 2026. Seed 12345 is a comparison model on the same split. The models
were trained on short trials, so their probabilities and 0.5 threshold are not
yet calibrated for a continuous recording in a new room.

The data path is: **real CSI packet → timestamp interpolation → per-channel
causal EMA → causal Butterworth → overlapping window → resample to 150 →
training scaler → CNN-GRU → probability → quality check and optional alarm**.
There is no PCA, augmentation, centered smoothing, or synthesized 100 Hz
packet clock. A serial line contributes at most one packet. The first 2 s of
packets establish a session sampling rate; those packets are then processed.
An initial 0.5 s of interpolated samples sets the EMA baseline, as in training.
Interpolation waits for the next real packet, so it adds at most one packet
interval of look-ahead to the already causal filtering. This delay must be
included when measuring live detection latency. A measured rate below 21 Hz
cannot support the 10 Hz filter and stops with an error.

## Prepare on the training machine

Run from the repository root with your environment's Python. The commands below
use `python`; on this Windows checkout, `.venv\Scripts\python.exe` can replace it.

```powershell
python -m live_continuous.export --experiment ml_model/experiments/multi_seed_multi_opi_15win_025_150_cutoff10_overlap05_exp_20261009_130213
python -m live_continuous.verify --experiment ml_model/experiments/multi_seed_multi_opi_15win_025_150_cutoff10_overlap05_exp_20261009_130213 --trial dataset_opi/walk/csi_walk_010_142026.csv
```

`export` needs PyTorch and joblib on the training computer. It writes two small
`weights.npz` files with matching `manifest.json` files under
`live_continuous/artifacts/cutoff10/seed_2026` and `seed_12345`. Each manifest
records the checkpoint, scaler and config hashes. `verify` compares both
exported models with PyTorch on saved validation and test windows, then checks
stream preprocessing against the training pipeline on an original trial. Do
not replace an artifact with a different `.npz` lacking this matching manifest.

## Replay and record

First put the new continuous CSV in the session layout described in
[`data_sessions/README.md`](../data_sessions/README.md), or pass its existing
absolute path. It must have `timestamp_us`, `sc_000`..`sc_055`, and ideally
`seq` and `rssi` columns. Replay and serial input call the same packet processor.
The live `--capture` file keeps every parsed real packet, including ones later
rejected by the timing or quality checks, so a later replay sees the same gaps.

```powershell
python -m live_continuous.run --replay data_sessions/room_b/2026-10-11_person_a_continuous_01/csi.csv --compare-model live_continuous/artifacts/cutoff10/seed_12345 --output data_sessions/room_b/2026-10-11_person_a_continuous_01/predictions_seed2026.csv
```

The default model is seed 2026; `--compare-model` adds seed 12345 probabilities
to the same rows. To evaluate seed 12345 with the same event scorer, run the
same replay again with `--model live_continuous/artifacts/cutoff10/seed_12345`
and a separate `--output` path, then score that output against the same
`events.csv`. Do not infer an event recall or false-alarm rate from window
probabilities alone. A replay of a short original trial is also useful for a
smoke test:

```powershell
python -m live_continuous.run --replay dataset_opi/walk/csi_walk_010_142026.csv --output live_continuous/smoke_predictions.csv
```

For the directly connected NanoESP on the Orange Pi, install NumPy and
pyserial for its 32 bit Python; only copy `live_continuous` and the exported
artifacts. PyTorch, scipy, joblib and ONNX are not required on the Pi.

```bash
python3 -m live_continuous.run --serial-port /dev/ttyUSB0 --capture data_sessions/room_b/live_01/csi.csv --output data_sessions/room_b/live_01/predictions_seed2026.csv
```

Use `--alarm` only when you explicitly want console alarm messages. It is off
by default while the new-room data is being evaluated. It prints on a
threshold crossing with a default 4 s cooldown; it does not send a notification
or operate a physical alarm. Every window is written to `predictions_*.csv`,
including `packet_rate` and `packet_gap` quality failures. Only `quality=ok`
windows receive model probabilities and may alarm. Defaults are at least 30
real packets/s in each 1.5 s window and no packet gap over 0.15 s. This
quality gate limits extrapolation and stale packet false alarms; it cannot
prove reliable detection in a new room. The companion `.run.json` records the
chosen model, threshold and quality settings. Source timestamps must be
monotonic and in microseconds; duplicate timestamps are counted and skipped.
The ESP's 32 bit timer wrap is unwrapped. A backwards jump indicating an ESP
restart ends the session; a packet gap over 1 s resets filter and window state
so the detector warms up again instead of inventing a long interpolated trace.

## Evaluate a continuous session

### Mark activities live from a second laptop

Start the detector on the Orange Pi from the repository root. Give this run a
new session directory. The marker server is optional; it only runs when
`--marker-port` is supplied. The example binds to the Pi's network interface
so the other laptop can connect. Use the serial device shown by your Pi.

```bash
python3 run_live_esp.py --port /dev/ttyACM0 --capture data_sessions/bedroom/live_01/csi_live.csv --output data_sessions/bedroom/live_01/predictions.csv --marker-port 8765 --marker-bind 0.0.0.0 --marker-events data_sessions/bedroom/live_01/events.csv --threshold 0.85
```

On the **marker laptop**, with this repository's `live_continuous` package
available, use the Pi's LAN IP address (the `--port` here is the marker TCP
port, not the ESP serial device):

```powershell
python -m live_continuous.mark_client --host <ORANGE_PI_IP> --port 8765
```

Use the original trial keys: `W` walk, `B` bend, `A` squat down, `U` squat
stand, `D` sit down, `E` sit stand, `T` static, `F` fall forward, `G` fall
backward, `H` fall sideways, and `J` fall sitting. Type the letter and press
**Enter at the activity start**; press **Enter again at its end**. There is
no fixed four second duration. Press `K` then Enter at the moment the person
gets up after a fall; this creates an instantaneous `got_up` marker. `C` then
Enter cancels an unfinished activity; `Q` quits. The client displays the CSI
time and packet sequence acknowledged by the Pi for each press.

The Pi writes `events.csv` for completed intervals and
`events.markers.csv` for every accepted keypress, including cancelled starts.
Completed `F/G/H/J` intervals have `event_type=fall` for the existing scorer
and retain their specific trial label in `activity`. `K` produces a separate
`got_up` row. Both files use the same first CSI packet as the prediction CSV's
time origin. Each marker also stores the latest CSI `seq`, unwrapped
`timestamp_us`, and the age of that packet when the Pi received the keypress.
This avoids synchronizing laptop clocks. A stale packet age warns of a queue
delay or CSI gap; check `events.markers.csv` and the raw capture before using
that boundary. A human keypress and network delivery still occur after the
physical motion, so these boundaries are operator estimates, not ground truth
to the millisecond. Have one person perform the action and a second person
watch and mark it. Keep the raw CSV, predictions, and both marker files together.

After the recording, score the saved predictions against `events.csv`:

```powershell
python -m live_continuous.score_events --predictions data_sessions/bedroom/live_01/predictions.csv --events data_sessions/bedroom/live_01/events.csv --threshold 0.85 --output data_sessions/bedroom/live_01/event_report.json
```

Set the scorer threshold and cooldown to the live run's values if you changed
them. The marker server refuses to overwrite existing marker files; use a new
session directory for each take. The two laptops must reach each other over
the chosen TCP port. If the client reports an unconfirmed request, inspect
the Pi's marker log before retrying: a disconnected acknowledgement does not
prove whether the Pi saved the marker.

### Annotate a recording afterward

Copy `data_sessions/events.example.csv` to the session as `events.csv` and mark
falls using seconds relative to the first accepted CSV packet. Leave only the
header for a no-fall session. Then run:

```powershell
python -m live_continuous.score_events --predictions data_sessions/room_b/2026-10-11_person_a_continuous_01/predictions_seed2026.csv --events data_sessions/room_b/2026-10-11_person_a_continuous_01/events.csv --output data_sessions/room_b/2026-10-11_person_a_continuous_01/event_report_seed2026.json
```

The report reconstructs alarm candidates from the saved probabilities, so
`--alarm` need not have been enabled during replay. It reports event recall,
first detection delay, false alarms, false alarms per quality-passed nonfall hour and quality
blocked windows. The default scoring rule counts detection from fall start
through fall end plus 2 s, with a 4 s cooldown. Save those rule settings with
each report and keep them fixed across rooms. Compare room and participant
sessions separately before pooling; do not tune on one room and report the
same room as independent evidence. Keep the original trial test split and new
continuous sessions distinct. A few seconds of recording yield a very unstable
false-alarms-per-hour estimate; include ordinary, no-fall activity over a
meaningful observation period.

Known limitation: training filtered each short trial using its own median
packet interval, whereas continuous mode estimates the rate once per session.
New-room packet rates and long gaps can therefore shift the distribution; the
quality columns expose this rather than silently duplicating the last packet.
