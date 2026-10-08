# Real-Time Fall Detection System (IoT Edge AI)

Repositori ini memuat *pipeline* Machine Learning dan sistem eksekusi *Real-Time Continuous* untuk proyek deteksi jatuh menggunakan sinyal CSI Wi-Fi pada perangkat *Edge* (Orange Pi & ESP32).

## 🚀 Komponen Utama

### 1. `realtime_detector.py` (Mesin Utama Edge Computing)
Script *Python* murni tanpa dependensi berat yang berjalan di Orange Pi. 
**Fitur Unggulan:**
- **Non-Blocking Serial Read:** Membaca data dari ESP32 via kabel USB pada 921600 baud dengan kecepatan stabil 100Hz tanpa resiko *packet drop*.
- **Real-Time Causal Preprocessing:** Dilengkapi algoritma *DC Removal (Exponential Moving Average)* dan *Butterworth Low-Pass Filter 20Hz (Direct Form II SOS)* untuk mencuci data *noise* lingkungan secara dinamis, sampel demi sampel.
- **Pure NumPy Inference Engine:** Memotong ketergantungan pada PyTorch atau ONNX (yang tidak didukung di Python 3.13 32-bit ARM). Eksekusi model 1D-CNN dan Bi-GRU dilakukan murni melalui aljabar linear NumPy. Waktu inferensi < 5ms.
- **Single-Line Dashboard:** Menampilkan persentase probabilitas AI secara langsung (*real-time*) di terminal beserta statistik kesehatan jaringan (Sequence Gap, Bandwidth).

### 2. `model_weights_c.npz` (Otak AI)
Ini adalah hasil kompresi model PyTorch (`.pt`) ke dalam matriks *dictionary* NumPy. Ukurannya hanya ~1.99MB namun memuat seluruh bobot (Weights & Biases) untuk arsitektur 1D-CNN dan Gated Recurrent Unit (GRU) yang telah teruji dengan akurasi tinggi.

### 3. `compare_models.py` (Script Validasi)
Program validasi laboratorium untuk membuktikan bahwa tebakan *Pure NumPy Engine* kita 100% kongruen secara matematis dengan *PyTorch Engine*. Script ini membandingkan langsung kedua output pada file log CSV yang sama, membuktikan nilai selisih absolut (Diff) senantiasa $< 1e-7$.

### 4. `ml_model/` & `preprocessing/` (Pipeline Pelatihan)
Berisi script-script yang digunakan untuk membangun ekosistem model dari nol (Offline Stage):
- **Feature Selection:** Menggunakan kompetisi algoritma (Bake-Off) dan memenangkan *Manual Variance* yang menghasilkan 12 *channel* terbaik.
- **Windowing & Normalization:** Pemotongan *Sliding Window* 2 detik (200 sampel) dengan *StandardScaler*.
- **CNN-GRU Architecture:** Dilatih menggunakan PyTorch di GPU, lalu diekstrak ke Numpy menggunakan script `extract_numpy_weights.py`.

## ⚙️ Konfigurasi Sistem (Config)

Parameter inti yang tertanam pada sistem:
- **Sampling Rate (TARGET_HZ):** `100 Hz`
- **Window Size:** `200` sampel (2 Detik)
- **Stride:** `25` sampel (Update tebakan per 0.25 Detik)
- **CSI Channels:** `12` dari 56 Subcarrier (Indices: `28, 29, 27, 30, 26, 25, 31, 24, 23, 32, 22, 33`)
- **Threshold Deteksi:** `0.5` (50%)
- **Alarm Cooldown:** `4.0` Detik (Menghindari *spamming* log saat deteksi).

## 🏃 Cara Menjalankan

Bawa Orange Pi Anda, sambungkan ESP32 ke port USB, pastikan tidak ada port lain yang bentrok, lalu eksekusi:

```bash
sudo python3 realtime_detector.py
```
*(Port default adalah `/dev/ttyACM1`. Sesuaikan konfigurasi di dalam file jika ESP32 terbaca di `ACM0` atau `USB0`)*.

---
*Dibuat untuk Sistem Capstone B-02 DTETI UGM 2026.*
