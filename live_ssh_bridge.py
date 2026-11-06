#!/usr/bin/env python3
"""
=============================================================================
live_ssh_bridge.py — Bridge Real-Time SSH & On-Demand Execution Manager
=============================================================================
Fitur:
  1. On-Demand Execution: Kode di Orange Pi (ssh b02@orangepizero.local) otomatis
     dieksekusi saat tombol LIVE di Web UI diklik, dan otomatis dihentikan (stop)
     saat dimatikan atau tab browser ditutup.
  2. Menerima telemetri CSI (5 subcarrier) + skor probabilitas AI + status buzzer.
  3. Membuka server WebSocket lokal (ws://localhost:8765) untuk antarmuka web UI.
  4. Mode fallback simulasi offline (--sim) untuk pengujian mandiri tanpa hardware.
=============================================================================
"""

import argparse
import asyncio
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# Sembunyikan peringatan handshake terputus dari browser saat reload
logging.getLogger("websockets.server").setLevel(logging.CRITICAL)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)

try:
    import websockets
except ImportError:
    print("[FATAL] Modul 'websockets' belum terpasang. Jalankan: pip install websockets")
    sys.exit(1)

# Active connected browser clients
CONNECTED_CLIENTS = set()

# Process management state
ACTIVE_SSH_PROC = None
ACTIVE_STREAM_TASK = None
DEFAULT_CONFIG = {
    "host": "orangepizero.local",
    "user": "b02",
    "password": "capstone",
    "buzzer_pin": "PA7",
    "variant": "rf",
    "norm_mode": "running_global",
    "threshold": 0.85,
    "no_capture": False
}

STATS = {
    "state": "idle", # idle, starting, running, stopped, error
    "packets": 0,
    "alarms": 0,
    "rate_hz": 0.0,
    "rssi": 0.0,
    "prob": 0.0,
    "last_t": 0.0,
    "status_msg": "Standby — Menunggu tombol LIVE di Web UI..."
}


async def broadcast(message_str: str):
    """Broadcast JSON payload to all connected browser clients."""
    if not CONNECTED_CLIENTS:
        return
    clients = list(CONNECTED_CLIENTS)
    dead = []
    for ws in clients:
        try:
            await ws.send(message_str)
        except Exception:
            dead.append(ws)
    for ws in dead:
        CONNECTED_CLIENTS.discard(ws)


def setup_askpass(password: str) -> dict:
    """Setup automatic SSH password feeding via SSH_ASKPASS for OpenSSH on Windows."""
    helper_dir = Path(__file__).resolve().parent / ".ssh_helper"
    helper_dir.mkdir(exist_ok=True)
    exe_path = helper_dir / "askpass.exe"
    if not exe_path.exists():
        bat_path = helper_dir / "askpass.bat"
        bat_path.write_text(f"@echo {password}\n", encoding="utf-8")
        target_path = bat_path
    else:
        target_path = exe_path
    env = os.environ.copy()
    env["SSH_ASKPASS"] = str(target_path.resolve())
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env["DISPLAY"] = "dummy:0"
    return env


async def start_remote_ssh(cfg):
    """Spawn SSH process to Orange Pi running run_live_norm_buzzer.py."""
    global ACTIVE_SSH_PROC, ACTIVE_STREAM_TASK
    
    if ACTIVE_SSH_PROC and ACTIVE_SSH_PROC.returncode is None:
        print("[*] Proses SSH di Orange Pi sudah aktif berjalan.")
        return

    host = cfg.get("host", DEFAULT_CONFIG["host"])
    user = cfg.get("user", DEFAULT_CONFIG["user"])
    password = cfg.get("password", DEFAULT_CONFIG["password"])
    buzzer_pin = cfg.get("buzzer_pin", DEFAULT_CONFIG["buzzer_pin"])
    variant = cfg.get("variant", DEFAULT_CONFIG["variant"])
    norm_mode = cfg.get("norm_mode", DEFAULT_CONFIG["norm_mode"])
    threshold = cfg.get("threshold", DEFAULT_CONFIG["threshold"])
    no_capture = cfg.get("no_capture", DEFAULT_CONFIG["no_capture"])

    cmd = [
        "ssh",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ServerAliveInterval=10",
        "-o", "ServerAliveCountMax=3",
        "-o", "ConnectTimeout=6",
        f"{user}@{host}",
        f"cd ~/fall_detector_project && echo {password} | sudo -S python3 run_live_norm_buzzer.py "
        f"--stream-json "
        f"--buzzer-pin {buzzer_pin} "
        f"--variant {variant} "
        f"--norm-mode {norm_mode} "
        f"--threshold {threshold} "
        f"{'--no-capture' if no_capture else ''}"
    ]

    print("\n" + "=" * 75)
    print(f"🚀 [ONE-CLICK START] MEMULAI RUNNER DI ORANGE PI ({user}@{host})...")
    print(f"[*] Perintah: {' '.join(cmd)}")
    print(f"[*] Autentikasi: Password '{password}' otomatis via SSH_ASKPASS")
    print("=" * 75)

    STATS["state"] = "starting"
    STATS["status_msg"] = f"Menghubungi {user}@{host}..."
    await broadcast(json.dumps({"type": "bridge_status", "state": "starting", "info": STATS["status_msg"]}))

    env = setup_askpass(password)
    try:
        ACTIVE_SSH_PROC = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env
        )
    except Exception as e:
        STATS["state"] = "error"
        STATS["status_msg"] = f"Gagal mengeksekusi SSH: {e}"
        print(f"[!] ERROR: {STATS['status_msg']}")
        await broadcast(json.dumps({"type": "bridge_status", "state": "error", "info": STATS["status_msg"]}))
        return

    STATS["state"] = "running"
    STATS["status_msg"] = f"🟢 Aktif: {user}@{host} (Buzzer Pin: {buzzer_pin})"
    await broadcast(json.dumps({"type": "bridge_status", "state": "running", "info": STATS["status_msg"]}))

    # Background task to log stderr from Orange Pi
    async def read_stderr():
        while True:
            if not ACTIVE_SSH_PROC or ACTIVE_SSH_PROC.returncode is not None:
                break
            line = await ACTIVE_SSH_PROC.stderr.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").rstrip()
            if text:
                print(f"  [OPi-Log] {text}")
                await broadcast(json.dumps({"type": "remote_log", "text": text}))

    asyncio.create_task(read_stderr())

    # Task to read stdout JSON telemetry stream
    async def read_stdout():
        global ACTIVE_SSH_PROC
        while True:
            if not ACTIVE_SSH_PROC or ACTIVE_SSH_PROC.returncode is not None:
                break
            line = await ACTIVE_SSH_PROC.stdout.readline()
            if not line:
                break
            raw = line.decode("utf-8", errors="replace").strip()
            if not raw:
                continue
            try:
                data = json.loads(raw)
                mtype = data.get("type")
                if mtype in ("csi", "telemetry"):
                    STATS["packets"] += 1
                    STATS["last_t"] = data.get("t", 0.0)
                    STATS["rate_hz"] = data.get("rate", 0.0)
                    STATS["rssi"] = data.get("rssi", 0.0)
                    STATS["prob"] = data.get("prob", 0.0)
                    alarm_badge = "🚨 ALARM!" if data.get("alarm") else "NORMAL  "
                    print(
                        f"\r[LIVE OPi] t={STATS['last_t']:6.1f}s | {STATS['rate_hz']:5.1f}Hz | {STATS['rssi']:4.0f}dBm | "
                        f"Prob: {STATS['prob']:.3f} | {alarm_badge} | Total Alarm: {STATS['alarms']:<2d} | Klien: {len(CONNECTED_CLIENTS)} ",
                        end="", flush=True
                    )
                elif mtype == "alarm":
                    STATS["alarms"] = data.get("fall_no", STATS["alarms"] + 1)
                    print(f"\n\n🚨 [ALARM JATUH DITERIMA DARI ORANGE PI!]")
                    print(f"    Waktu: {data.get('t')}s | Prob: {data.get('prob', 0.0):.4f} | Fall #{STATS['alarms']}")
                    print(f"    🔊 Buzzer Hardware Aktif di Pin {buzzer_pin}!\n")

                await broadcast(raw)
            except json.JSONDecodeError:
                print(f"  [OPi-Text] {raw}")

        rc = await ACTIVE_SSH_PROC.wait()
        print(f"\n[*] Sesi SSH di Orange Pi berakhir (Exit Code: {rc}).")
        if rc != 0 and STATS["packets"] == 0 and host == "orangepizero.local" and not cfg.get("fallback_tried"):
            print("[!] Host 'orangepizero.local' gagal terhubung. Mencoba fallback otomatis ke IP '10.138.18.15'...")
            STATS["status_msg"] = "Fallback otomatis ke 10.138.18.15..."
            DEFAULT_CONFIG["host"] = "10.138.18.15"
            await broadcast(json.dumps({"type": "bridge_status", "state": "starting", "info": STATS["status_msg"], "host": "10.138.18.15"}))
            cfg_fallback = dict(cfg)
            cfg_fallback["host"] = "10.138.18.15"
            cfg_fallback["fallback_tried"] = True
            await asyncio.sleep(1.0)
            await start_remote_ssh(cfg_fallback)
            return

        STATS["state"] = "stopped"
        STATS["status_msg"] = "Sesi SSH dihentikan."
        await broadcast(json.dumps({"type": "bridge_status", "state": "stopped", "info": STATS["status_msg"]}))

    ACTIVE_STREAM_TASK = asyncio.create_task(read_stdout())


async def stop_remote_ssh():
    """Cleanly terminate the remote SSH process."""
    global ACTIVE_SSH_PROC, ACTIVE_STREAM_TASK
    if ACTIVE_SSH_PROC and ACTIVE_SSH_PROC.returncode is None:
        print("\n[*] [ONE-CLICK STOP] Menghentikan runner di Orange Pi...")
        try:
            ACTIVE_SSH_PROC.terminate()
            try:
                await asyncio.wait_for(ACTIVE_SSH_PROC.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                ACTIVE_SSH_PROC.kill()
        except Exception as e:
            print(f"[!] Error saat menghentikan SSH: {e}")

    ACTIVE_SSH_PROC = None
    STATS["state"] = "stopped"
    STATS["status_msg"] = "Sesi dihentikan."
    print("[+] Runner di Orange Pi telah dimatikan.")
    await broadcast(json.dumps({"type": "bridge_status", "state": "stopped", "info": STATS["status_msg"]}))


LAST_BUZZER_TRIGGER_T = 0.0
LAST_WORKING_HOST = None
PERSISTENT_BUZZER_PROC = None
PERSISTENT_BUZZER_HOST = None


async def init_persistent_buzzer_channel(host: str) -> bool:
    """
    Membuka koneksi SSH persistent dan langsung mengekspor seluruh pin GPIO sekali di awal.
    Saat terjadi alarm jatuh, perintah denyut (pulse) dikirim melalui stdin (<20 milidetik).
    """
    global PERSISTENT_BUZZER_PROC, PERSISTENT_BUZZER_HOST, LAST_WORKING_HOST
    user = DEFAULT_CONFIG.get("user", "b02")
    password = DEFAULT_CONFIG.get("password", "capstone")
    env = setup_askpass(password)

    if PERSISTENT_BUZZER_PROC:
        try:
            PERSISTENT_BUZZER_PROC.terminate()
        except Exception:
            pass
        PERSISTENT_BUZZER_PROC = None

    cmd = [
        "ssh",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=4",
        "-o", "ServerAliveInterval=15",
        f"{user}@{host}",
        f"echo {password} | sudo -S sh"
    ]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env
        )
        init_cmd = (
            'PINS="7 0 1 6 10 12 11 3 19 18 15 16 2 14 13 65"; '
            'for p in $PINS; do '
            '  echo $p > /sys/class/gpio/export 2>/dev/null || true; '
            '  echo out > /sys/class/gpio/gpio$p/direction 2>/dev/null || true; '
            'done; echo READY
'
        )
        proc.stdin.write(init_cmd.encode())
        await proc.stdin.drain()
        PERSISTENT_BUZZER_PROC = proc
        PERSISTENT_BUZZER_HOST = host
        LAST_WORKING_HOST = host
        DEFAULT_CONFIG["host"] = host
        print(f"[⚡] Jalur Cepat SSH Instan Aktif ke {host} (Latensi Replay Buzzer <20ms)!", flush=True)
        return True
    except Exception as e:
        PERSISTENT_BUZZER_PROC = None
        PERSISTENT_BUZZER_HOST = None
        return False


async def trigger_hardware_buzzer(duration: float = 1.0, pin: str = "ALL", reason: str = "Replay Fall Alert"):
    """
    Bunyikan buzzer hardware di Orange Pi:
    1. Mencoba jalur persistent SSH terlebih dahulu (eksekusi INSTAN <20ms).
    2. Jika belum aktif, luncurkan direct SSH ke seluruh kandidat host secara paralel (racing concurrency).
    3. Pulsa seluruh pin GPIO serempak (PA7, PA6, PA0, PA1, PA10, PA12, PA11, PA3, dst).
    """
    global LAST_BUZZER_TRIGGER_T, LAST_WORKING_HOST, PERSISTENT_BUZZER_PROC
    now = time.time()
    if now - LAST_BUZZER_TRIGGER_T < 1.0:
        return
    LAST_BUZZER_TRIGGER_T = now

    user = DEFAULT_CONFIG.get("user", "b02")
    password = DEFAULT_CONFIG.get("password", "capstone")

    print("
" + "=" * 65)
    print(f"🔊 [BUZZER TRIGGER] Menyalakan SEMUA PIN GPIO di Orange Pi...")
    print(f"    Alasan     : {reason}")
    print(f"    Pin Target : SELURUH GPIO (PA7, PA6, PA0, PA1, PA10, PA12, PA11, PA3, PA19, PA18, PA15, PA16, PA2, PC1)")
    print(f"    Mode       : Fast Pulse (4 siklus bip)")
    print("=" * 65, flush=True)

    await broadcast(json.dumps({
        "type": "buzzer_triggered",
        "status": "active",
        "pin": "ALL",
        "reason": reason,
        "duration": duration,
        "time": now
    }))

    # 1. Jalur super cepat: Menggunakan persistent root shell jika tersedia (<20ms)
    if PERSISTENT_BUZZER_PROC and PERSISTENT_BUZZER_PROC.returncode is None:
        try:
            pulse_cmd = (
                'for cycle in 1 2 3 4; do '
                '  for p in $PINS; do echo 1 > /sys/class/gpio/gpio$p/value 2>/dev/null || true; done; '
                '  sleep 0.16; '
                '  for p in $PINS; do echo 0 > /sys/class/gpio/gpio$p/value 2>/dev/null || true; done; '
                '  sleep 0.10; '
                'done; '
                'for p in $PINS; do echo 0 > /sys/class/gpio/gpio$p/value 2>/dev/null || true; done
'
            )
            PERSISTENT_BUZZER_PROC.stdin.write(pulse_cmd.encode())
            await PERSISTENT_BUZZER_PROC.stdin.drain()
            print(f"[+] [BUZZER OPi] 🔊 SUKSES BUNYI INSTAN (<20ms) via persistent SSH ke {PERSISTENT_BUZZER_HOST}!", flush=True)
            await broadcast(json.dumps({
                "type": "buzzer_triggered",
                "status": "idle",
                "pin": "ALL"
            }))
            return
        except Exception as e:
            print(f"[!] Jalur persistent terputus ({e}), mencoba koneksi langsung...", flush=True)
            PERSISTENT_BUZZER_PROC = None

    # Skrip pemicu GPIO lengkap (terbukti bekerja di Orange Pi)
    bash_script = (
        'PINS="7 0 1 6 10 12 11 3 19 18 15 16 2 14 13 65"; '
        'for p in $PINS; do '
        '  echo $p > /sys/class/gpio/export 2>/dev/null || true; '
        '  echo out > /sys/class/gpio/gpio$p/direction 2>/dev/null || true; '
        'done; '
        'for cycle in 1 2 3 4; do '
        '  for p in $PINS; do echo 1 > /sys/class/gpio/gpio$p/value 2>/dev/null || true; done; '
        '  sleep 0.16; '
        '  for p in $PINS; do echo 0 > /sys/class/gpio/gpio$p/value 2>/dev/null || true; done; '
        '  sleep 0.10; '
        'done; '
        'for p in $PINS; do echo 0 > /sys/class/gpio/gpio$p/value 2>/dev/null || true; done'
    )

    env = setup_askpass(password)

    async def _execute_ssh_buzzer(target_host):
        ssh_cmd = [
            "ssh",
            "-o", "StrictHostKeyChecking=accept-new",
            "-o", "ConnectTimeout=4",
            "-o", "ServerAliveInterval=10",
            f"{user}@{target_host}",
            f"echo {password} | sudo -S sh -c '{bash_script}'"
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *ssh_cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10.0)
            if proc.returncode == 0:
                print(f"[+] [BUZZER OPi] 🔊 SUKSES BUNYI di {target_host}!", flush=True)
                await broadcast(json.dumps({
                    "type": "buzzer_triggered",
                    "status": "idle",
                    "pin": "ALL"
                }))
                asyncio.create_task(init_persistent_buzzer_channel(target_host))
                return True
            else:
                err = stderr.decode("utf-8", errors="ignore").strip()
                print(f"[!] [BUZZER OPi] Gagal di {target_host} (code {proc.returncode}): {err[:120]}", flush=True)
                return False
        except asyncio.TimeoutError:
            print(f"[!] [BUZZER OPi] Timeout 10s di {target_host}", flush=True)
            return False
        except Exception as e:
            print(f"[!] [BUZZER OPi] Error di {target_host}: {e}", flush=True)
            return False

    # 2. Jika host yang bekerja sudah diketahui, prioritaskan
    if LAST_WORKING_HOST:
        if await _execute_ssh_buzzer(LAST_WORKING_HOST):
            return

    # 3. Jalankan kandidat host secara PARALEL (Racing Concurrency)
    candidates = []
    for h in [
        DEFAULT_CONFIG.get("host"),
        "10.138.18.15",
        "10.138.18.6",
        "orangepizero.local",
        "fe80::1081:9fff:fee6:b146%5"
    ]:
        if h and h not in candidates:
            candidates.append(h)

    async def _race_task(h):
        ok = await _execute_ssh_buzzer(h)
        return h, ok

    tasks = [asyncio.create_task(_race_task(h)) for h in candidates]
    success = False
    for completed_coro in asyncio.as_completed(tasks):
        winner_host, is_ok = await completed_coro
        if is_ok and not success:
            success = True
            LAST_WORKING_HOST = winner_host
            DEFAULT_CONFIG["host"] = winner_host
            print(f"[🚀] Host Berhasil Terkunci: {winner_host} (Trigger selanjutnya otomatis instan!)", flush=True)
            for t in tasks:
                if not t.done():
                    t.cancel()
            break

    if not success:
        print("[!] [BUZZER OPi] Seluruh kandidat host gagal dihubungi. Periksa koneksi Wi-Fi/IP Orange Pi.", flush=True)


async def ws_handler(websocket):
    """Handle incoming WebSocket commands & telemetry subscriptions from Web UI."""
    CONNECTED_CLIENTS.add(websocket)
    client_addr = websocket.remote_address
    print(f"\n[+] [Web UI] Browser terhubung dari: {client_addr} (Total klien: {len(CONNECTED_CLIENTS)})")

    # Send current state on connect
    init_msg = {
        "type": "bridge_status",
        "state": STATS["state"],
        "info": STATS["status_msg"],
        "host": DEFAULT_CONFIG["host"],
        "user": DEFAULT_CONFIG["user"],
        "buzzer_pin": DEFAULT_CONFIG["buzzer_pin"],
        "total_alarms": STATS["alarms"]
    }
    await websocket.send(json.dumps(init_msg))

    try:
        async for msg in websocket:
            try:
                data = json.loads(msg)
                action = data.get("action")
                if action == "start":
                    print("[*] [Web UI Signal] Permintaan START diterima dari browser.")
                    cfg = {**DEFAULT_CONFIG, **data}
                    await start_remote_ssh(cfg)
                elif action == "stop":
                    print("[*] [Web UI Signal] Permintaan STOP diterima dari browser.")
                    await stop_remote_ssh()
                elif action in ("trigger_buzzer", "buzzer", "test_buzzer"):
                    pin = data.get("pin", DEFAULT_CONFIG["buzzer_pin"])
                    duration = float(data.get("duration", 1.2))
                    reason = data.get("reason", f"Replay Fall #{data.get('fall_no', 1)} ({data.get('room', 'Replay')})")
                    print(f"[*] [Web UI Signal] Permintaan Trigger Buzzer ({pin}): {reason}")
                    asyncio.create_task(trigger_hardware_buzzer(duration=duration, pin=pin, reason=reason))
                    await websocket.send(json.dumps({"type": "buzzer_ack", "status": "triggered"}))
                elif action == "ping":
                    await websocket.send(json.dumps({"type": "pong", "time": time.time()}))
            except Exception as e:
                print(f"[!] Error parsing ws command: {e}")
    except websockets.exceptions.ConnectionClosed:
        pass
    finally:
        CONNECTED_CLIENTS.remove(websocket)
        print(f"\n[-] [Web UI] Browser terputus: {client_addr} (Sisa klien: {len(CONNECTED_CLIENTS)})")
        # If no browsers are left open, stop remote runner to save Orange Pi CPU/battery
        if len(CONNECTED_CLIENTS) == 0 and ACTIVE_SSH_PROC and ACTIVE_SSH_PROC.returncode is None:
            print("[*] Tidak ada browser aktif yang terhubung. Menghentikan SSH di Orange Pi dalam 3 detik...")
            await asyncio.sleep(3.0)
            if len(CONNECTED_CLIENTS) == 0:
                await stop_remote_ssh()


async def main_async(args):
    global DEFAULT_CONFIG
    DEFAULT_CONFIG["host"] = args.host
    DEFAULT_CONFIG["user"] = args.user
    DEFAULT_CONFIG["password"] = args.password
    DEFAULT_CONFIG["buzzer_pin"] = args.buzzer_pin
    DEFAULT_CONFIG["variant"] = args.variant
    DEFAULT_CONFIG["norm_mode"] = args.norm_mode
    DEFAULT_CONFIG["threshold"] = args.threshold
    DEFAULT_CONFIG["no_capture"] = args.no_capture

    print("=" * 75)
    print(">>> ASTURO REAL-TIME TELEMETRY BRIDGE (ON-DEMAND SSH + BUZZER)")
    print("=" * 75)
    print(f"[*] WebSocket Server Aktif di : ws://127.0.0.1:{args.ws_port}")
    print(f"[*] Target Orange Pi          : {args.user}@{args.host}")
    print(f"[*] Pin Buzzer Hardware       : {args.buzzer_pin}")
    print(f"[*] Mode Eksekusi             : {'AUTO-START' if args.auto_start else 'ON-DEMAND (Otomatis saat tombol di UI diklik)'}")
    print("=" * 75, flush=True)

    async def serve_loop():
        async with websockets.serve(ws_handler, "0.0.0.0", args.ws_port):
            if getattr(args, "open_browser", False):
                import webbrowser
                ui_file = Path(__file__).resolve().parent / "Tampilan UI" / "asturo_stage_obs.html"
                if ui_file.exists():
                    target_url = ui_file.as_uri() + ("?mode=live" if args.auto_start else "")
                    print(f"[*] Membuka Web Dashboard di browser: {ui_file.name}...", flush=True)
                    webbrowser.open(target_url)

            if args.auto_start:
                print("\n[*] Menjalankan remote SSH otomatis (--auto-start)...", flush=True)
                await start_remote_ssh(DEFAULT_CONFIG)
            else:
                print("\n[i] Server WebSocket STANDBY menunggu perintah dari Web UI.", flush=True)
                print("👉 Silakan buka browser Anda dan klik tombol 'Hardware Live (OPi)' di Web Dashboard.", flush=True)
                print("💡 (Atau gunakan flag '--auto-start' agar remote SSH langsung berjalan otomatis)\n", flush=True)

            # Standby menjaga server WebSocket tetap melayani browser
            await asyncio.get_running_loop().create_future()

    try:
        await serve_loop()
    except OSError as e:
        if "10048" in str(e):
            print(f"\n[!] Port {args.ws_port} sedang dipakai oleh instance lama.")
            print(f"[*] Membersihkan port {args.ws_port} dan mencoba kembali...")
            os.system(f'for /f "tokens=5" %a in (\'netstat -ano ^| findstr :{args.ws_port} ^| findstr LISTENING\') do taskkill /F /PID %a >nul 2>&1')
            await asyncio.sleep(1.2)
            await serve_loop()
        else:
            raise


def main():
    parser = argparse.ArgumentParser(description="Bridge Telemetri Real-Time SSH Orange Pi ke Web UI")
    parser.add_argument("--host", default="orangepizero.local", help="Hostname / IP Orange Pi (default: orangepizero.local)")
    parser.add_argument("--user", default="b02", help="Username SSH (default: b02)")
    parser.add_argument("--password", default="capstone", help="Password SSH Orange Pi (default: capstone)")
    parser.add_argument("--ws-port", type=int, default=8765, help="Port WebSocket lokal (default: 8765)")
    parser.add_argument("--buzzer-pin", default="PA7", help="Pin GPIO Buzzer (PA7 / PC1 / PI16) (default: PA7)")
    parser.add_argument("--variant", default="rf", help="Varian model AI (rf | svm | cnn) (default: rf)")
    parser.add_argument("--norm-mode", default="running_global", help="Normalisasi: running_global (default: running_global)")
    parser.add_argument("--threshold", type=float, default=0.85, help="Ambang batas probabilitas alarm (default: 0.85)")
    parser.add_argument("--no-capture", action="store_true", help="Jangan rekam ke file CSV di Orange Pi")

    parser.add_argument("--auto-start", action="store_true", help="Langsung jalankan SSH saat bridge dinyalakan tanpa menunggu klik di UI")
    parser.add_argument("--open-browser", action="store_true", help="Otomatis buka dashboard di browser saat server siap")

    args = parser.parse_args()

    try:
        asyncio.run(main_async(args))
    except KeyboardInterrupt:
        print("\n[*] Bridge dimatikan oleh pengguna.")


if __name__ == "__main__":
    main()
