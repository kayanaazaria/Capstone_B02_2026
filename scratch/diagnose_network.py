import subprocess
import socket
import sys
import os

print("=" * 65)
print("🔍 DIAGNOSTIK KONEKSI LAPTOP <-> ORANGE PI ZERO")
print("=" * 65)

# 1. Cek info Wi-Fi laptop saat ini
ssid = "Unknown"
laptop_ip = "Unknown"
try:
    res = subprocess.run(["netsh", "wlan", "show", "interfaces"], capture_output=True, text=True)
    for line in res.stdout.splitlines():
        if "SSID" in line and "BSSID" not in line:
            ssid = line.split(":")[-1].strip()
            break
except Exception:
    pass

try:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect(("8.8.8.8", 80))
    laptop_ip = s.getsockname()[0]
    s.close()
except Exception:
    pass

print(f"[*] Status Wi-Fi Laptop : {ssid}")
print(f"[*] IP Laptop Saat Ini  : {laptop_ip}")
print("-" * 65)

if "UGM-Secure" in ssid or "UGM-Guest" in ssid:
    print("⚠️  CATATAN PENTING JARINGAN KAMPUS (UGM-Secure):")
    print("   UGM-Secure menerapkan Client Isolation (AP Isolation) dan berada")
    print("   di subnet 10.235.164.x, sehingga tidak dapat terhubung langsung ke")
    print("   perangkat IoT/Orange Pi yang biasanya berada di UGM-IoT (10.138.x.x)")
    print("   atau Hotspot.")
    print("-" * 65)

# 2. Cek ping dan port 22 ke host target
targets = ["10.138.18.15", "10.138.18.6", "orangepizero.local"]
any_reachable = False

for target in targets:
    print(f"[*] Memeriksa ke {target}...", end=" ", flush=True)
    # Cek socket port 22
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.5)
    try:
        s.connect((target, 22))
        s.close()
        print("✅ TERHUBUNG! (Port 22 SSH Aktif)")
        any_reachable = True
    except Exception as e:
        print(f"❌ Tidak merespon ({e})")

print("-" * 65)
if any_reachable:
    print("🎉 Orange Pi DITEMUKAN dan SIAP DIGUNAKAN!")
    print("   Buzzer dan telemetry bridge akan berfungsi normal.")
else:
    print("💡 PANDUAN PENYELESAIAN JIKA ORANGE PI TIDAK MERESPON:")
    print("   1. Pastikan Orange Pi Zero sudah menyala (LED indikator menyala).")
    print("   2. Hubungkan laptop dan Orange Pi ke Wi-Fi / Hotspot HP yang sama.")
    print("   3. Jika Anda tahu IP Orange Pi saat ini, jalankan runner dengan:")
    print("      live_ssh_bridge.py --host <IP_ORANGE_PI>")
print("=" * 65)
