#!/usr/bin/env python3

import os, sys, csv, time, queue, threading, argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import serial

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────
BAUD_RATE   = 921600
WINDOW_SEC  = 4.0
SAMPLE_RATE = 100
WINDOW_N    = int(WINDOW_SEC * SAMPLE_RATE)
N_SC        = 64
SKIP_IDX    = set(range(0, 4)) | {32} | set(range(61, 64))
VALID_IDX   = [i for i in range(N_SC) if i not in SKIP_IDX]
N_VALID     = len(VALID_IDX)

ACTIVITIES = {
    'w': 'walk', 'b': 'bend', 'a': 'squat_down', 
    'u': 'squat_stand', 'd': 'sit_down', 'e': 'sit_stand', 
    't': 'static', 'f': 'fall_forward', 'g': 'fall_backward',
    'h': 'fall_sideways', 'j': 'fall_sitting',
}

# ─────────────────────────────────────────────────────────────
# SHARED STATE
# ─────────────────────────────────────────────────────────────
string_q = queue.Queue(maxsize=20000)
log_q    = queue.Queue(maxsize=10000)

recording    = False
rec_activity = None
rec_start    = 0.0
rec_frames   = []
counts       = {}
out_dir      = './datasets'

# Guards all reads/writes of recording / rec_activity / rec_start / rec_frames --
# these are touched by parser_thread, recording_watchdog, and keyboard_listener.
rec_lock = threading.Lock()

# Signals every thread to stop cleanly (set on Ctrl+C or 'Q'), instead of
# daemon threads getting hard-killed mid-write on process exit.
shutdown_event = threading.Event()

# Health-check accumulators (reset every summary interval)
stats_lock = threading.Lock()

# Serial-reader statistics
rx_lines       = 0
rx_bytes       = 0
rx_errors      = 0
string_q_drops = 0

# Parser statistics
pkt_ok     = 0
pkt_bad    = 0
seq_gaps   = 0
last_seq   = None
rssi_hist  = []
amp_hist   = []


def safe_get(lst, idx):
    try:
        return lst[idx].strip()
    except Exception:
        return ''


class Tee:
    """Mirrors everything written to sys.stdout into a log file too, so every
    print() anywhere in the script (health-check lines, [SAVED]/[WARN]/[ERROR]
    messages, from any thread) gets captured automatically -- no need to touch
    individual print() call sites. Lock keeps concurrent threads' writes from
    interleaving mid-line in the log file."""
    def __init__(self, *streams):
        self.streams = streams
        self._lock = threading.Lock()

    def write(self, data):
        with self._lock:
            for s in self.streams:
                s.write(data)
                s.flush()

    def flush(self):
        with self._lock:
            for s in self.streams:
                s.flush()


# ─────────────────────────────────────────────────────────────
# PARSER (same field layout as terminal_visualizer.py)
# ─────────────────────────────────────────────────────────────
def parse_line(line: str):
    if 'CSI_DATA' not in line:
        return None
    try:
        b0 = line.index('[')
        b1 = line.rindex(']')
        csi_raw = line[b0:b1 + 1]
        parts   = line[:b0].rstrip(',"').split(',')
        if len(parts) < 14:
            return None

        raw_vals = csi_raw.strip('[]').split(',')
        try:
            # Fast-path: map(int) runs entirely in C and is 10x faster
            vals = list(map(int, raw_vals))
        except ValueError:
            # Fallback if there are malformed strings
            vals = [int(x) for x in raw_vals if x.strip().lstrip('-').isdigit()]
        if len(vals) < N_SC * 2:
            return None

        im  = np.array(vals[0::2], dtype=float)
        re  = np.array(vals[1::2], dtype=float)
        amp = np.sqrt(im**2 + re**2)[VALID_IDX]

        rssi = int(parts[3]) if parts[3].lstrip('-').isdigit() else -70
        seq  = int(parts[1]) if parts[1].lstrip('-').isdigit() else None

        return {'amp': amp, 'rssi': rssi, 'seq': seq, 'raw': parts}
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────
# THREAD 1: SERIAL READER — only job is read + queue, nothing else
# ─────────────────────────────────────────────────────────────
def serial_reader(ser):
    global rx_lines, rx_bytes, rx_errors, string_q_drops

    buffer = bytearray()

    while not shutdown_event.is_set():
        try:
            # Read in chunks to drastically reduce CPU load on Linux
            waiting = getattr(ser, 'in_waiting', 1)
            chunk = ser.read(min(waiting if waiting > 0 else 1, 8192))

            if not chunk:
                continue

            # Count raw bytes exactly as they arrive from serial, before
            # decoding, line reconstruction, parsing, or queueing.
            with stats_lock:
                rx_bytes += len(chunk)

            buffer.extend(chunk)

            while b'\n' in buffer:
                line_end = buffer.find(b'\n')
                line = buffer[:line_end].decode(
                    'utf-8', errors='ignore'
                ).strip()
                del buffer[:line_end + 1]

                if line:
                    # ESP-side diagnostic line: show it directly instead of sending it
                    # through the CSI parser, where it would be counted as malformed.
                    if line.startswith('CSI_STATS,'):
                        print(f"[ESP] {line}")
                        continue

                    # Count complete CSI/output lines reconstructed from the
                    # incoming serial byte stream.
                    with stats_lock:
                        rx_lines += 1

                    try:
                        string_q.put_nowait(line)
                    except queue.Full:
                        with stats_lock:
                            string_q_drops += 1

        except Exception as e:
            with stats_lock:
                rx_errors += 1

            print(f"[DEBUG] Error in reader thread: {e}")
            time.sleep(1)


# ─────────────────────────────────────────────────────────────
# THREAD 2: PARSER + STATS ACCUMULATOR (no console writes here)
# ─────────────────────────────────────────────────────────────
def parser_thread():
    global pkt_ok, pkt_bad, seq_gaps, last_seq
    while not shutdown_event.is_set():
        try:
            line = string_q.get(timeout=1.0)
        except queue.Empty:
            continue

        fr = parse_line(line)
        with stats_lock:
            if fr is None:
                pkt_bad += 1
                continue
            pkt_ok += 1
            rssi_hist.append(fr['rssi'])
            amp_hist.append(float(np.mean(fr['amp'])))
            if fr['seq'] is not None:
                if last_seq is not None:
                    gap = (fr['seq'] - last_seq - 1) % 65536
                    if 0 < gap < 1000:  # ignore counter wraparound noise
                        seq_gaps += gap
                last_seq = fr['seq']

        try:
            log_q.put_nowait(fr)
        except queue.Full:
            pass

        # Check-and-append must be one atomic step, or a frame can land in
        # rec_frames right as recording_watchdog/keyboard_listener are
        # mid-way through copying/clearing it (see rec_lock usages there).
        with rec_lock:
            if recording:
                rec_frames.append(fr)


# ─────────────────────────────────────────────────────────────
# THREAD 3: BUFFERED CSV WRITER — same schema as terminal_visualizer.py
# ─────────────────────────────────────────────────────────────
def _build_row(fr):
    raw = fr['raw']
    amp = list(fr['amp'])
    seq, mac, rssi = safe_get(raw, 1), safe_get(raw, 2), safe_get(raw, 3)
    noise_floor    = safe_get(raw, 5)
    fft_gain       = safe_get(raw, 6)
    agc_gain       = safe_get(raw, 7)
    channel        = safe_get(raw, 8)
    ts_us          = safe_get(raw, 9)
    csi_len        = safe_get(raw, 12)
    try:
        snr = int(rssi) - int(noise_floor)
    except Exception:
        snr = ''
    wall = datetime.now().strftime('%H:%M:%S.%f')[:-3]
    return ([ts_us, wall, seq, mac, rssi, channel, noise_floor, snr,
             fft_gain, agc_gain, '', '', '', csi_len]
            + np.round(amp[:N_VALID], 4).tolist())


def raw_logger(path: str):
    sc_cols = [f'sc_{i:03d}' for i in range(N_VALID)]
    header  = (["timestamp_us", "wall_time", "seq", "mac", "rssi",
                "channel", "noise_floor", "snr", "fft_gain", "agc_gain",
                "compensate_gain", "secondary_ch", "rx_state", "csi_len"]
               + sc_cols)

    buffer, FLUSH_ROWS, FLUSH_SEC = [], 500, 2.0
    last_flush = time.time()

    with open(path, 'w', newline='', buffering=1) as f:
        writer = csv.writer(f)
        writer.writerow(header)
        while not shutdown_event.is_set():
            try:
                fr = log_q.get(timeout=FLUSH_SEC)
            except queue.Empty:
                fr = None

            if fr is not None:
                buffer.append(_build_row(fr))

            now = time.time()
            if buffer and (len(buffer) >= FLUSH_ROWS or now - last_flush >= FLUSH_SEC):
                writer.writerows(buffer)
                f.flush()
                buffer.clear()
                last_flush = now

        # Shutdown requested: drain whatever's still queued and flush
        # everything before the file closes, so quitting never loses the
        # last chunk of already-parsed data sitting in the buffer/queue.
        while True:
            try:
                fr = log_q.get_nowait()
            except queue.Empty:
                break
            buffer.append(_build_row(fr))
        if buffer:
            writer.writerows(buffer)
            f.flush()


# ─────────────────────────────────────────────────────────────
# THREAD 4: PERIODIC HEALTH-CHECK LOG — replaces the live dashboard
# ─────────────────────────────────────────────────────────────
def health_check_loop(interval_sec):
    global pkt_ok, pkt_bad, seq_gaps
    global rx_lines, rx_bytes, rx_errors, string_q_drops

    while not shutdown_event.wait(interval_sec):
        with stats_lock:
            ok, bad, gaps = pkt_ok, pkt_bad, seq_gaps

            lines       = rx_lines
            bytes_recv  = rx_bytes
            errors      = rx_errors
            queue_drops = string_q_drops

            rssi_arr = np.array(rssi_hist) if rssi_hist else np.array([0.0])
            amp_arr  = np.array(amp_hist) if amp_hist else np.array([0.0])

            pkt_ok = pkt_bad = seq_gaps = 0
            rx_lines = rx_bytes = rx_errors = string_q_drops = 0

            rssi_hist.clear()
            amp_hist.clear()

        # Serial-reader measurements
        rx_hz       = lines / interval_sec
        serial_kbps = (bytes_recv * 8 / 1000) / interval_sec
        avg_line    = bytes_recv / lines if lines > 0 else 0.0

        # Parser measurement
        parse_hz = ok / interval_sec

        drop_pct = 100 * gaps / max(ok + gaps, 1)

        q_parse = string_q.qsize()
        q_log   = log_q.qsize()

        with rec_lock:
            rec_flag = f"REC:{rec_activity}" if recording else "idle"

        ts = datetime.now().strftime('%H:%M:%S')

        print(f"[{ts}] rx={rx_hz:6.1f}Hz  parse={parse_hz:6.1f}Hz  "
              f"serial={serial_kbps:7.1f}kbps  avg_line={avg_line:6.0f}B  "
              f"ok={ok:5d}  bad={bad:3d}  "
              f"seq_gaps={gaps:4d}({drop_pct:4.1f}%)  "
              f"rssi={rssi_arr.mean():6.1f}dBm  "
              f"amp_mean={amp_arr.mean():6.2f}  amp_std={amp_arr.std():5.2f}  "
              f"[{rec_flag}]  q_parse={q_parse:5d}  q_log={q_log:5d}  "
              f"q_drop={queue_drops:4d}  rx_err={errors:3d}")

        if lines > 0 and rx_hz < SAMPLE_RATE * 0.5:
            print(f"  [WARN] serial receive rate is under 50% of expected "
                  f"{SAMPLE_RATE}Hz -- bottleneck may be upstream of parsing "
                  f"(ESP output, USB/serial link, or serial-reader performance).")

        if lines > 0 and parse_hz < rx_hz * 0.8:
            print(f"  [WARN] parser is processing substantially fewer valid CSI "
                  f"frames than serial_reader receives -- check bad frames and "
                  f"watch q_parse for sustained growth.")

        if q_parse > 1000:
            print(f"  [WARN] parser queue backlog is high "
                  f"(q_parse={q_parse}) -- parser is likely not keeping up "
                  f"with incoming data.")

        if q_log > 1000:
            print(f"  [WARN] logger queue backlog is high "
                  f"(q_log={q_log}) -- CSV writer may not be keeping up "
                  f"with parsed frames.")

        if queue_drops > 0:
            print(f"  [WARN] parser input queue was full and dropped "
                  f"{queue_drops} received lines during this interval.")

        if errors > 0:
            print(f"  [WARN] serial reader encountered {errors} exception(s) "
                  f"during this interval.")

        if drop_pct > 5:
            print(f"  [WARN] sequence gaps at {drop_pct:.1f}% -- packets are "
                  f"being dropped between the ESP and this script.")

        if bad > ok * 0.1 and ok + bad > 20:
            print(f"  [WARN] malformed-frame rate is high -- check for "
                  f"interleaved ESP_LOG output corrupting CSI_DATA lines "
                  f"(consider silencing non-essential ESP_LOGI calls).")


# ─────────────────────────────────────────────────────────────
# WINDOW SAVE + RECORDING WATCHDOG
# ─────────────────────────────────────────────────────────────
def _to_int(s):
    try:
        return int(s)
    except (TypeError, ValueError):
        return None


def _window_diagnostics(frames):
    """Real duration + estimated missing packets, from actual seq/timestamp_us
    values -- not from comparing against a fixed nominal frame count."""
    first_ts, last_ts = _to_int(frames[0]['raw'][9]), _to_int(frames[-1]['raw'][9])
    first_sq, last_sq = _to_int(frames[0]['raw'][1]), _to_int(frames[-1]['raw'][1])

    parts = []
    if first_ts is not None and last_ts is not None and last_ts >= first_ts:
        parts.append(f", ~{(last_ts - first_ts) / 1e6:.2f}s captured")
    if first_sq is not None and last_sq is not None:
        span = (last_sq - first_sq) % 65536  # tolerate counter wraparound
        expected = span + 1
        missing  = expected - len(frames)
        if missing > 0:
            parts.append(f", ~{missing} missing by seq")
    return ''.join(parts)


def save_window(frames, activity, idx):
    """Saves exactly the frames that were actually received -- no padding,
    no filled-in duplicates. Missing samples are simply absent rows.

    seq and timestamp_us are written per row (not just a sequential frame
    index) so the preprocessing pipeline's interpolation step can detect
    *where* gaps happened and by how much real time, rather than assuming
    every row is evenly spaced.
    """
    folder = Path(out_dir) / activity
    folder.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime('%H%M%S')
    fn = folder / f"csi_{activity}_{idx:03d}_{ts}.csv"
    sc_cols = [f'sc_{i:03d}' for i in range(N_VALID)]
    with open(fn, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seq', 'timestamp_us', 'rssi'] + sc_cols)
        for fr in frames:
            amp = list(fr['amp'])
            if len(amp) < N_VALID:
                amp += [0.0] * (N_VALID - len(amp))
            seq    = safe_get(fr['raw'], 1)
            ts_us  = safe_get(fr['raw'], 9)
            w.writerow([seq, ts_us, fr['rssi']] + np.round(amp, 4).tolist())
    return fn


def recording_watchdog():
    global recording, rec_frames
    while not shutdown_event.is_set():
        time.sleep(0.1)

        # Copy-the-frames + flip-the-flag must be one atomic step under the
        # lock -- otherwise a frame from parser_thread can land in the gap
        # between the copy and recording=False and get silently lost.
        with rec_lock:
            due = recording and (time.time() - rec_start) >= WINDOW_SEC
            if due:
                act    = rec_activity
                frames = rec_frames.copy()   # take everything actually captured --
                recording = False            # never clip by an assumed frame count
                rec_frames = []

        if not due:
            continue
        if not frames:
            print(f"[WARN] no frames captured for {act}")
            continue

        counts[act] = counts.get(act, 0) + 1
        idx  = counts[act]
        path = save_window(frames, act, idx)

        diag = _window_diagnostics(frames)
        print(f"[SAVED] {act:8s} #{idx:03d} ({len(frames)} frames"
              f"{diag}) -> {path.name}")


# ─────────────────────────────────────────────────────────────
# KEYBOARD LISTENER (optional — disable with --no-label)
# ─────────────────────────────────────────────────────────────
def keyboard_listener():
    global recording, rec_activity, rec_start, rec_frames

    old = None
    if os.name == 'nt':
        import msvcrt
        def getch():
            if msvcrt.kbhit():
                return msvcrt.getch().decode('utf-8', errors='ignore').lower()
            return None
    else:
        import tty, termios, select
        fd  = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        def getch():
            if select.select([sys.stdin], [], [], 0)[0]:
                return sys.stdin.read(1).lower()
            return None

    try:
        while not shutdown_event.is_set():
            k = getch()
            if k:
                with rec_lock:
                    busy = recording
                if not busy:
                    if k == 'q':
                        print("[INFO] quit requested -- shutting down cleanly...")
                        shutdown_event.set()   # let main() orchestrate a real
                        break                   # shutdown instead of os._exit(0)
                    elif k in ACTIVITIES:
                        act = ACTIVITIES[k]
                        # set-flags + clear-list must be one atomic step, or a
                        # frame from parser_thread can land between them and
                        # get wiped by the clear right after.
                        with rec_lock:
                            recording, rec_activity, rec_start = True, act, time.time()
                            rec_frames = []
                        print(f"[REC] {act.upper()} recording {WINDOW_SEC}s...")
            time.sleep(0.02)
    except Exception:
        pass
    finally:
        # Always restore the terminal, even on error/exit -- otherwise the
        # shell is left in cbreak mode (no line buffering/echo) afterward.
        if old is not None:
            import termios
            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old)


# ─────────────────────────────────────────────────────────────
# REPLAY MODE — test the full pipeline without any hardware connected.
# Feeds lines from a text file through the exact same serial_reader ->
# parser -> writer -> health-check -> shutdown path as a real port would.
# ─────────────────────────────────────────────────────────────
class FakeSerial:
    def __init__(self, path, rate_hz=100):
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            self._lines = f.readlines()
        self._idx   = 0
        self._delay = 1.0 / rate_hz if rate_hz > 0 else 0
        self.dtr = self.rts = False

    def readline(self):
        if self._idx >= len(self._lines):
            time.sleep(0.1)   # EOF: idle like a real port with no new data
            return b''
        # simulate rate
        time.sleep(self._delay)
        line = self._lines[self._idx]
        self._idx += 1
        return line.encode('utf-8')

    def read(self, size=1):
        # Fallback for chunked reader (simple implementation)
        return self.readline()

    def close(self):
        pass

    def set_buffer_size(self, **kwargs):
        pass

    def reset_input_buffer(self):
        pass


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
def main():
    global out_dir, recording
    p = argparse.ArgumentParser(description='Capstone B-02 headless CSI logger')
    p.add_argument('--port', help='Serial port, e.g. COM12 or /dev/ttyUSB0')
    p.add_argument('--replay-file',
                    help='Replay a saved raw log file instead of a real port '
                         '(no hardware needed) -- for testing the pipeline.')
    p.add_argument('--replay-rate', default=100.0, type=float,
                    help='Lines/sec to replay at (default 100, matches target rate)')
    p.add_argument('--baud', default=BAUD_RATE, type=int)
    p.add_argument('--out', default='./datasets')
    p.add_argument('--log-dir', default='hasil_log_test',
                    help='Folder (under --out) to save the terminal health-check '
                         'log to, so it can be traced back to the saved CSVs '
                         '(default: hasil_log_test)')
    p.add_argument('--summary-sec', default=3.0, type=float,
                    help='Interval for health-check summary lines (default 3s)')
    p.add_argument('--no-label', action='store_true',
                    help='Disable keyboard labeling (pure passthrough logging)')
    args = p.parse_args()
    out_dir = args.out
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    # One timestamp shared by both output files, so a CSV and its matching
    # health-check log are trivially traceable back to each other by name.
    session_ts = datetime.now().strftime('%Y%m%d_%H%M%S')

    log_dir = Path(out_dir) / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    health_log_path = log_dir / f"session_{session_ts}.log"
    health_log_file = open(health_log_path, 'w')
    sys.stdout = Tee(sys.__stdout__, health_log_file)
    print(f"[LOG] terminal output also saving -> {health_log_path}")

    for act in ACTIVITIES.values():
        folder = Path(out_dir) / act
        counts[act] = len(list(folder.glob('*.csv'))) if folder.exists() else 0

    if not args.port and not args.replay_file:
        print("[ERROR] provide either --port <device> or --replay-file <path>")
        sys.exit(1)

    try:
        if args.replay_file:
            ser = FakeSerial(args.replay_file, rate_hz=args.replay_rate)
            print(f"[OK] replaying {args.replay_file} at ~{args.replay_rate:.0f} lines/s "
                  f"(no hardware)")
        else:
            ser = serial.Serial(args.port, args.baud, timeout=0.1)
            try:
                ser.set_buffer_size(rx_size=131072)
            except AttributeError:
                pass
            ser.dtr = False
            ser.rts = False
            ser.reset_input_buffer()
            print(f"[OK] serial {args.port} @ {args.baud}")
    except Exception as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    log_path = Path(out_dir) / f"csi_log_{session_ts}.csv"
    print(f"[LOG] writing continuous raw log -> {log_path}")
    print(f"[LOG] health-check summary every {args.summary_sec}s (no live dashboard)")
    if not args.no_label:
        print("[KEYS] " + '  '.join(f'{k.upper()}={v}' for k, v in ACTIVITIES.items()) + "  Q=quit")

    threads = [
        threading.Thread(target=serial_reader, args=(ser,), daemon=True),
        threading.Thread(target=parser_thread, daemon=True),
        threading.Thread(target=raw_logger, args=(str(log_path),), daemon=True),
        threading.Thread(target=health_check_loop, args=(args.summary_sec,), daemon=True),
        threading.Thread(target=recording_watchdog, daemon=True),
    ]
    if not args.no_label:
        threads.append(threading.Thread(target=keyboard_listener, daemon=True))
    for t in threads:
        t.start()

    try:
        while not shutdown_event.is_set():
            time.sleep(0.2)
    except KeyboardInterrupt:
        print("\n[INFO] Ctrl+C -- shutting down cleanly...")
    finally:
        shutdown_event.set()

        # If a recording was in progress, salvage whatever was captured
        # instead of silently discarding that trial.
        with rec_lock:
            was_recording = recording
            act    = rec_activity
            frames = rec_frames.copy()
            recording = False

        if was_recording and frames:
            counts[act] = counts.get(act, 0) + 1
            idx  = counts[act]
            path = save_window(frames, act, idx)
            diag = _window_diagnostics(frames)
            print(f"[SAVED] {act:8s} #{idx:03d} ({len(frames)} frames{diag}) "
                  f"-> {path.name}  [PARTIAL -- interrupted before {WINDOW_SEC}s]")
        elif was_recording:
            print(f"[WARN] recording for {act} was interrupted with no frames captured")

        # Give threads a moment to notice shutdown_event and exit their
        # loops -- raw_logger's final drain+flush happens in this window.
        for t in threads:
            t.join(timeout=3.0)

        ser.close()
        print(f"\nSession done. Dataset: {out_dir}")
        for act, n in counts.items():
            print(f"  {act:10s}: {n}")
        print(f"Health-check log saved: {health_log_path}")

        # Restore stdout and close the log file last, so everything above
        # (including this line) is captured in the saved log too.
        sys.stdout = sys.__stdout__
        health_log_file.close()


if __name__ == '__main__':
    main()
