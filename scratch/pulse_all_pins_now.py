import sys
import os
import subprocess
import time

print("=========================================================================")
print("  TEST RUNNER: MEMBUNYIKAN BUZZER PADA SELURUH PIN GPIO ORANGE PI ZERO")
print("=========================================================================")

user = "b02"
password = "capstone"
hosts = ["10.138.18.15", "10.138.18.6", "orangepizero.local"]

helper_dir = os.path.abspath(".ssh_helper")
askpass_exe = os.path.join(helper_dir, "askpass.exe")
env = os.environ.copy()
if os.path.exists(askpass_exe):
    env["SSH_ASKPASS"] = askpass_exe
    env["SSH_ASKPASS_REQUIRE"] = "force"
    env["DISPLAY"] = "dummy:0"

bash_script = (
    'PINS="7 0 1 6 10 12 11 3 19 18 15 16 2 14 13 65"; '
    'for p in $PINS; do '
    '  echo $p > /sys/class/gpio/export 2>/dev/null || true; '
    '  echo out > /sys/class/gpio/gpio$p/direction 2>/dev/null || true; '
    'done; '
    'for cycle in 1 2 3 4 5; do '
    '  for p in $PINS; do echo 1 > /sys/class/gpio/gpio$p/value 2>/dev/null || true; done; '
    '  sleep 0.18; '
    '  for p in $PINS; do echo 0 > /sys/class/gpio/gpio$p/value 2>/dev/null || true; done; '
    '  sleep 0.12; '
    'done; '
    'for p in $PINS; do echo 0 > /sys/class/gpio/gpio$p/value 2>/dev/null || true; done'
)

success = False
for host in hosts:
    print(f"[*] Mencoba koneksi ke {user}@{host}...")
    cmd = [
        "ssh",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=4",
        f"{user}@{host}",
        f"echo {password} | sudo -S sh -c '{bash_script}'"
    ]
    try:
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=12)
        if res.returncode == 0:
            print(f"[+] 🔊 SUKSES! Seluruh PIN GPIO di {host} telah dipulsa (5x bip)!")
            success = True
            break
        else:
            print(f"[!] Gagal di {host} (Exit code: {res.returncode}):")
            if res.stderr.strip():
                print(f"    {res.stderr.strip()}")
    except subprocess.TimeoutExpired:
        print(f"[!] Timeout koneksi ke {host} (Orange Pi tidak merespon dalam 12 detik).")
    except Exception as e:
        print(f"[!] Error: {e}")

if not success:
    print("\n" + "=" * 65)
    print("[!] PERINGATAN: Tidak ada host Orange Pi yang merespon.")
    print("    Penyebab umum:")
    print("    1. Laptop terhubung ke Wi-Fi kampus (misal UGM-Secure) yang memblokir koneksi peer-to-peer.")
    print("    2. Orange Pi mendapatkan IP baru atau berada di Wi-Fi / Hotspot lain.")
    print("    Solusi: Sambungkan laptop dan Orange Pi ke Wi-Fi / Hotspot HP yang sama.")
    print("=" * 65)
