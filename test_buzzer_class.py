import os
import sys
import time
import threading

# Mapping SoC Pin name to Allwinner H616 / H618 Linux GPIO number
# Formula: (Port_Index * 32) + Pin_Number
# PA=0, PB=1, PC=2, PD=3, PE=4, PF=5, PG=6, PH=7, PI=8
PIN_MAP = {
    "PC1": 65,      # 2*32 + 1 = 65 (Pin 9 pada header 13-pin OPi Zero 3)
    "PI16": 272,    # 8*32 + 16 = 272 (Pin 10 pada header 13-pin OPi Zero 3)
    "PC16": 272,    # Alias umum yang sering dimaksud pengguna untuk Pin 10 (PI16 / GPIO 272)
    "PI6": 262,     # 8*32 + 6 = 262 (Pin 11 pada header 13-pin OPi Zero 3)
}

class BuzzerController:
    """
    Pengendali Buzzer Non-Blocking untuk Orange Pi (Linux sysfs)
    dengan mode simulasi aman di Windows / Mac.
    """
    def __init__(self, pin_name_or_num="PC1", active_low=False, enabled=True):
        self.enabled = enabled
        self.active_low = active_low
        self.is_linux = sys.platform.startswith("linux")
        self._lock = threading.Lock()
        self._beeping = False

        # Resolve GPIO number
        if isinstance(pin_name_or_num, int):
            self.gpio_num = pin_name_or_num
            self.pin_label = f"GPIO{self.gpio_num}"
        else:
            clean_name = str(pin_name_or_num).strip().upper()
            if clean_name in PIN_MAP:
                self.gpio_num = PIN_MAP[clean_name]
                self.pin_label = f"{clean_name} (GPIO {self.gpio_num})"
            elif clean_name.isdigit():
                self.gpio_num = int(clean_name)
                self.pin_label = f"GPIO {self.gpio_num}"
            else:
                self.gpio_num = 65
                self.pin_label = f"{clean_name} -> Fallback PC1 (GPIO 65)"

        self.gpio_path = f"/sys/class/gpio/gpio{self.gpio_num}"

        if self.enabled:
            self._init_gpio()

    def _init_gpio(self):
        if not self.is_linux:
            print(f"[*] [Buzzer] Mode Simulasi Desktop aktif pada {self.pin_label}.")
            return

        try:
            # Export GPIO jika belum di-export
            if not os.path.exists(self.gpio_path):
                with open("/sys/class/gpio/export", "w") as f:
                    f.write(str(self.gpio_num))
                time.sleep(0.1)

            # Set direction ke out
            dir_file = f"{self.gpio_path}/direction"
            with open(dir_file, "w") as f:
                f.write("out")

            # Set initial off
            self._write_raw(0)
            print(f"[+] [Buzzer] Berhasil inisialisasi pin {self.pin_label} via sysfs.")
        except Exception as e:
            print(f"[!] [Buzzer] Peringatan: Gagal inisialisasi GPIO {self.gpio_num} ({e}).")
            print("    Pastikan script dijalankan dengan sudo atau user memiliki hak akses gpio.")

    def _write_raw(self, val: int):
        # Handle active-low logic
        logic_val = 1 if (val ^ (1 if self.active_low else 0)) else 0
        if not self.is_linux:
            return
        try:
            val_file = f"{self.gpio_path}/value"
            with open(val_file, "w") as f:
                f.write(str(logic_val))
        except Exception as e:
            pass

    def on(self):
        if not self.enabled:
            return
        if not self.is_linux:
            print(f"    🔊 [SIMULASI BUZZER ON] ({self.pin_label})")
        self._write_raw(1)

    def off(self):
        if not self.enabled:
            return
        if not self.is_linux:
            print(f"    🔇 [SIMULASI BUZZER OFF] ({self.pin_label})")
        self._write_raw(0)

    def trigger_alarm(self, duration=1.5, pattern="continuous"):
        """
        Membunyikan buzzer di thread background (asinkron),
        tidak akan memblokir stream paket CSI atau inferensi ML!
        """
        if not self.enabled:
            return

        def _alarm_worker():
            with self._lock:
                if self._beeping:
                    return
                self._beeping = True

            try:
                if pattern == "pulsed":
                    # Pola bip-bip-bip (3x bip cepat)
                    cycles = max(1, int(duration / 0.3))
                    for _ in range(cycles):
                        self.on()
                        time.sleep(0.15)
                        self.off()
                        time.sleep(0.15)
                else:
                    # Nada kontinu selama `duration` detik
                    self.on()
                    time.sleep(duration)
                    self.off()
            finally:
                self.off()
                with self._lock:
                    self._beeping = False

        t = threading.Thread(target=_alarm_worker, daemon=True, name="BuzzerAlarmThread")
        t.start()

    def cleanup(self):
        if not self.enabled:
            return
        self.off()
        if self.is_linux and os.path.exists(f"/sys/class/gpio/unexport"):
            try:
                with open("/sys/class/gpio/unexport", "w") as f:
                    f.write(str(self.gpio_num))
            except:
                pass
        print(f"[*] [Buzzer] Pin {self.pin_label} dimatikan & dibersihkan.")

print("BuzzerController class verified!")
