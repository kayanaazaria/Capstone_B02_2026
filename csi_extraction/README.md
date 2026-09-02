# Headless CSI Extraction Logger

Modul ini bertanggung jawab untuk mengekstrak, mem-parsing, dan melabeli data *Channel State Information* (CSI) dari antarmuka Native USB-CDC Nano ESP32-C6. Skrip ini didesain menggunakan arsitektur *multithreading* yang sangat ringan (tanpa antarmuka visual) untuk mencegah *bottleneck* CPU dan *packet drop* saat dieksekusi di *edge device* (Orange Pi Zero LTS).

## Arsitektur Pipeline
Ekstraktor membagi beban kerja ke dalam 4 *threads* independen:
1. **Serial Reader:** Membaca aliran teks serial secepat mungkin ke dalam *memory queue*.
2. **Parser:** Mengurai *string* raw 64-subcarrier (HT20) menjadi matriks I/Q secara asinkron.
3. **Buffered CSV Writer:** Menulis file log utama secara berkala untuk meminimalkan I/O *disk*.
4. **Watchdog & Health Check:** Mencetak diagnostik kesehatan aliran data dan mengatur pemotongan *window* dataset.

## Penggunaan (Usage)

### 1. Live Hardware Logging (Untuk Orange Pi / PC)
Gunakan mode ini saat NanoESP32-C6 terhubung melalui USB. Data mentah harian akan dicatat secara kontinu, dan penekanan tombol akan memotong data menjadi sampel aktivitas berdurasi 9.5 detik.

```bash
# Windows
python csi_logger_headless.py --port COM12 --out ./datasets
python csi_logger_headless.py --port COM12 --out ./datasets --summary-sec 5
  
# Linux / Orange Pi
python csi_logger_headless.py --port /dev/ttyUSB0 --out ./datasets
python csi_logger_headless.py --port /dev/ttyUSB0 --out ./datasets --no-label
```
### Kontrol Keyboard (Labeling)

Saat skrip berjalan dalam mode interaktif (tanpa argumen `--no-label`), Anda dapat menekan tombol-tombol berikut pada keyboard untuk merekam sampel aktivitas:

| Tombol | Aktivitas | Deskripsi Window |
| :---: | :--- | :--- |
| **W** | `walk` | Merekam aktivitas berjalan |
| **B** | `bend` | Merekam aktivitas membungkuk |
| **A** | `squat` | Merekam aktivitas jongkok |
| **D** | `sit` | Merekam aktivitas duduk |
| **F** | `fall_forward` | Merekam aktivitas jatuh (Target utama deteksi) ke arah depan |
| **R** | `fall_backward` | Merekam aktivitas jatuh ke arah belakang |
| **Y** | `fall_sideways` | Merekam aktivitas jatuh ke arah samping |
| **G** | `fall_sitting` | Merekam aktivitas jatuh dari duduk |
| **T** | `static` | Merekam kondisi latar belakang / diam tanpa gerakan |
| **Q** | `quit` | Menghentikan program secara aman, menguras buffer, dan menyimpan sesi |

### 2. Replay Mode (Untuk Pengujian Pipeline P2)
Gunakan mode ini untuk menguji algoritma pra-pemrosesan (preprocessing) tanpa harus menyalakan atau menghubungkan mikrokontroler. Sistem akan mengumpankan file log mentah ke dalam pipeline parser seolah-olah data tersebut datang dari port fisik dengan kecepatan 100Hz.

```bash
python csi_logger_headless.py --replay-file tests/sample_raw_esp_log.txt --out ./dataset_test
```
### 3. Simpan Hasil Log Terminal
Gunakan mode ini jika ingin otomatis menyimpan health check summary log dan tetap bisa memantau real time di terminal. Namun, dengan pengaturan saat ini, file hasil log tersebut akan ter-overwrite jika dijalankan ulang.
```bash
python -u csi_logger_headless.py --port COM9 --out ./dataset_test | Tee-Object hasil_log.txt
```

## Troubleshooting & Validasi
Jika log Health Check mencetak peringatan `[WARN]`, lakukan validasi perangkat keras menggunakan skrip uji untuk memastikan pemancar tidak bergeser ke parameter 40MHz (HT40).

```bash
python tests/validate_ht20.py tests/sample_raw_esp_log.txt
```