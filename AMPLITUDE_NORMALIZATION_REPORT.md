# Laporan Optimisasi & Normalisasi Rentang Amplitudo CSI Lintas Ruangan (Cross-Room Amplitude Normalization)

**Proyek:** Capstone Fall Detection DTETI UGM 2026 — Tim B-02  
**Tanggal:** 24 Oktober 2026  
**Branch:** `live-continuous-marker`

---

## 1. Latar Belakang Masalah: Mengapa Karakteristik Sinyal Berbeda Drastis Antar Ruangan?

Pada pengujian multi-ruangan (`lab_n207`, `corridor_m`, `office_f`, `office_m`) dan pengujian *live real-time* di laptop (`COM13`), ditemukan fenomena ketimpangan skala amplitudo CSI yang sangat ekstrem meskipun firmware ESP32 RX sudah mengaktifkan `CONFIG_GAIN_CONTROL` dan `CONFIG_FORCE_GAIN`:

| Dataset / Sesi Ruangan | Jumlah File | Mean Carrier Amplitude ($\bar{A}$) | Rentang Min–Max $\bar{A}$ | Simpangan Baku Gerakan ($\sigma_{\text{AC}}$) | Rata-rata RSSI | Rasio $\sigma_{\text{AC}} / \bar{A}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`lab_n207`** (Dataset OPi Awal) | 110 trial | **21.78** | 13.93 – 26.23 | 2.99 | -75.5 dBm | ~0.14 – 0.25 |
| **`corridor_m`** (Koridor) | 58 trial | **16.58** | 7.90 – 37.11 | 4.89 | -81.6 dBm | ~0.29 |
| **`office_f`** (Ruang Dosen F) | 56 trial | **64.79** | 46.87 – 80.24 | 11.62 | -69.3 dBm | ~0.18 – 0.27 |
| **`office_m`** (Ruang Dosen M) | 56 trial | **47.90** | 34.55 – 64.15 | 14.80 | -75.1 dBm | ~0.31 |
| **Live Laptop (`COM13` Multi-Model)** | Live Stream | **6.99 – 15.60** | 6.99 – 26.48 | 2.64 – 5.06 | -81.3 dBm | ~0.32 – 0.37 |

### Akar Masalah Fisika RF & Pipeline Sebelumnya
1. **Penguncian AGC di Firmware ESP32 RX (`app_main.c`):**
   - Pada 100 paket pertama (~1 detik awal), firmware mengunci `agc_gain_baseline` dan `fft_gain_baseline` agar gain tidak melompat-lompat di tengah jalan.
   - Namun, penguncian ini **tidak menyamakan level amplitudo antar ruangan/jarak**. Ketika jarak TX–RX atau redaman multipath ruangan berbeda, amplitudo dasar (*carrier baseline* $B(t)$) bisa berbeda hingga **9.3× lipat** (dari `6.99` hingga `64.79`).
2. **Modulasi Multipath Bersifat Multiplikatif (Proporsional terhadap Carrier):**
   - Secara fisika propagasi RF, pantulan tubuh manusia memodulasi sinyal pembawa secara proporsional:
     $$A(t, c) = B(t, c) \cdot (1 + m(t, c))$$
   - Pada pipeline v1 sebelumnya (`remove_dc` dan `StreamPreprocessor._filtered`), penghilangan komponen statis (DC removal) hanya menggunakan **pengurangan aditif**:
     $$y_{\text{old}}(t, c) = A(t, c) - B(t, c) = B(t, c) \cdot m(t, c)$$
   - Akibatnya, faktor skala ruangan $B(t, c)$ **masih tertinggal di dalam sinyal $y_{\text{old}}(t, c)$**!
   - Dampaknya fatal ketika seluruh ruangan digabung: goyangan jalan kaki biasa (`walk`) di `office_f` memiliki $\sigma_{\text{AC}} = 15.68$, yang nilainya **3× lebih besar** daripada puncak goyangan jatuh (`fall`) di `lab_n207` ($\text{Peak}_{95} = 5.46$)!

---

## 2. Solusi & Metode Normalisasi yang Diimplementasikan

Untuk menghilangkan ketergantungan terhadap jarak TX–RX, redaman ruangan, dan nilai kuncian AGC awal tanpa merusak profil *frequency-selective fading* antar-subcarrier, kita mengimplementasikan dan membandingkan **2 metode normalisasi kausal** (dibandingkan dengan baseline `NONE`):

### A. `STARTUP_GLOBAL` (Kalibrasi Penuh Saat Startup Awal)
Menggunakan rata-rata amplitudo penuh dari seluruh 56 subcarrier pada masa pemanasan awal (*warmup* 0.5 detik pertama saat sistem mulai menerima paket, $\bar{B}_0 = \frac{1}{56}\sum_{c=0}^{55} B_0(c)$) sebagai pembagi kalibrasi tetap:
$$y_{\text{startup}}(t, c) = \frac{A(t, c) - B(t, c)}{\max(\bar{B}_0, 1.0)} \times A_{\text{ref}}, \quad (A_{\text{ref}} = 20.0)$$

### B. `RUNNING_GLOBAL` (Normalisasi Rata-Rata Carrier EMA Berjalan — **Metode Terbaik**)
Menggunakan rata-rata *carrier baseline* EMA kausal ($\tau = 3.0\text{ s}$) lintas 56 subcarrier pada setiap saat ($\bar{B}(t) = \frac{1}{56}\sum_{c=0}^{55} B(t, c)$):
$$y_{\text{running}}(t, c) = \frac{A(t, c) - B(t, c)}{\max(\bar{B}(t), 1.0)} \times A_{\text{ref}}, \quad (A_{\text{ref}} = 20.0)$$

> **Mengapa Membagi dengan Rata-Rata 56 Subcarrier ($\bar{B}(t)$) dan Bukan Per-Subcarrier ($B(t, c)$)?**  
> Jika setiap subcarrier dibagi dengan baseline dirinya sendiri, subcarrier yang sedang berada di titik *deep multipath null* ($B(t, c) \approx 1\text{–}2$) akan dikalikan dengan faktor yang sangat besar sehingga memperbesar derau kuantisasi (*quantization noise*). Dengan membagi menggunakan rata-rata global 56 subcarrier $\bar{B}(t)$, faktor pengali gain ruangan/jarak ($G$) terhapus 100% secara eksak ($\frac{G \cdot A - G \cdot B}{G \cdot \bar{B}} = \frac{A - B}{\bar{B}}$) sambil tetap menjaga rasio kekuatan alami antar-subcarrier!

### Dampak Langsung pada Keseragaman Sinyal Antar-Ruangan
Setelah melewati normalisasi dan filter Butterworth LPF 10 Hz:

| Mode Normalisasi | `lab_n207` (Walk Std / Fall Peak) | `corridor_m` (Walk Std / Fall Peak) | `office_f` (Walk Std / Fall Peak) | `office_m` (Walk Std / Fall Peak) | **Cross-Room Walk CV%** *(Makin kecil makin seragam)* | **Cross-Room Fall CV%** *(Makin kecil makin seragam)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NONE` (Lama)** | `4.04` / `5.46` | `6.85` / `6.04` | `15.68` / `17.56` | `19.57` / `24.07` | **54.8%** ❌ | **59.3%** ❌ |
| **`STARTUP_GLOBAL`** | `5.85` / `4.83` | `6.80` / `11.21` | `5.30` / `5.67` | `9.61` / `11.53` | **24.1%** ✅ | **37.0%** ✅ |
| **`RUNNING_GLOBAL`** 🏆 | `5.75` / `4.79` | `6.57` / `10.19` | `5.00` / `5.52` | `9.07` / `10.94` | **23.2%** 🏆 | **34.7%** 🏆 |

Variasi rentang sinyal lintas ruangan berhasil ditekan **lebih dari separuh** (CV% turun dari `54.8%` menjadi `23.2%`).

---

## 3. Hasil Eksperimen Training & Evaluasi pada 5 Arsitektur Model

Seluruh 4 ruangan (`3003 window` berukuran `150 × 56` dari `274 trial` valid; `2123` non-fall, `629` fall, `251` ambiguous boundary dieksklusi) diproses ulang dan diuji menggunakan **5 arsitektur model** (`CNN-GRU`, `1D-CNN`, `CNN-BiGRU`, `Random Forest`, `SVM-RBF`).

### 3.1. Evaluasi *Pooled All-Rooms Fixed Split* (`SPLIT_SEED = 42`, Tanpa Kebocoran Trial)
Semua ruangan digabung dan dibagi per-trial (70% Train / 15% Val / 15% Held-Out Test):

| Arsitektur Model | Mode Normalisasi | Window F1 | Window Recall | Window Precision | False Positive (Window) | **Event F1 (Per-Trial)** | **Event Recall (Deteksi Jatuh)** | **Event False Alarm (Trial)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **SVM-RBF** | `NONE` | 0.698 | 61.9% | 80.0% | 15.0 | 0.800 | 93.3% (14/15) | 6.0 |
| **SVM-RBF** | `STARTUP_GLOBAL` | 0.767 | 68.0% | 88.0% | 9.0 | 0.848 | 93.3% (14/15) | 4.0 |
| **SVM-RBF** | **`RUNNING_GLOBAL`** 🏆 | **0.798 (+10.0%)** | **73.2%** | **87.7%** | **10.0** | **0.882 (+8.2%)** | **100.0% (15/15)** | **4.0 (-33%)** |
| **Random Forest** | `NONE` | 0.780 | 71.1% | 86.3% | 11.0 | 0.743 | 86.7% (13/15) | 7.0 |
| **Random Forest** | `STARTUP_GLOBAL` | 0.752 | 63.9% | 91.2% | 6.0 | 0.800 | 80.0% (12/15) | 3.0 |
| **Random Forest** | **`RUNNING_GLOBAL`** 🏆 | **0.778** | 67.0% | **92.9%** | **5.0 (-55%)** | **0.839 (+9.6%)** | **86.7% (13/15)** | **3.0 (-57%)** |
| **1D-CNN (no GRU)** | `NONE` | 0.705 | 71.6% | 69.5% | 30.5 | 0.694 | 83.3% | 8.5 |
| **1D-CNN (no GRU)** | `STARTUP_GLOBAL` | 0.715 | 67.5% | 76.6% | 21.0 | 0.761 | 83.3% | 5.5 |
| **1D-CNN (no GRU)** | **`RUNNING_GLOBAL`** 🏆 | **0.752 (+4.7%)** | **77.3%** | **73.3%** | **28.0** | **0.774 (+8.0%)** | **96.7%** | **8.0** |
| **CNN-BiGRU** | `NONE` | 0.617 | 60.3% | 64.4% | 32.0 | 0.674 | 70.0% | 5.5 |
| **CNN-BiGRU** | `STARTUP_GLOBAL` | 0.548 | 62.9% | 51.6% | 68.0 | 0.697 | 93.3% | 11.5 |
| **CNN-BiGRU** | **`RUNNING_GLOBAL`** | **0.628** | **76.8%** | 55.9% | 76.0 | **0.712** | **100.0%** | 13.0 |
| **CNN-GRU** | `NONE` | 0.642 | 71.1% | 58.4% | 49.0 | 0.666 | 86.7% | 11.0 |
| **CNN-GRU** | **`STARTUP_GLOBAL`** | 0.625 | **82.5%** | 51.9% | 86.5 | **0.697** | **100.0%** | 13.5 |
| **CNN-GRU** | `RUNNING_GLOBAL` | 0.534 | 77.3% | 41.0% | 110.0 | 0.633 | 96.7% | 16.5 |

---

### 3.2. Evaluasi *Cross-Room Generalization* (*Leave-One-Room-Out* / Ruangan Baru Tanpa Kalibrasi Ulang)
Pengujian paling realistis untuk deployment: model dilatih pada 2 ruangan dan diuji pada **ruangan ke-3 yang belum pernah dilihat sama sekali saat training** (Rata-rata Makro dari 3 Fold: *Test Unseen Office*, *Test Unseen Corridor*, *Test Unseen Lab*):

| Arsitektur Model | `NONE` (Win F1 / Event F1 / Event Rec) | `STARTUP_GLOBAL` (Win F1 / Event F1 / Event Rec) | **`RUNNING_GLOBAL` (Win F1 / Event F1 / Event Rec)** | Peningkatan Lintas Ruangan (`RUNNING` vs `NONE`) |
| :--- | :---: | :---: | :---: | :--- |
| **1D-CNN (no GRU)** | `0.493` / `0.613` / `60.0%` | `0.590` / `0.636` / `79.2%` | **`0.636` / `0.673` / `83.3%`** | **+14.3% Win F1, +23.3% Event Recall** 🏆 |
| **Random Forest** | `0.234` / `0.518` / `41.7%` | `0.550` / `0.655` / `67.5%` | **`0.562` / `0.715` / `77.5%`** | **+32.8% Win F1, +19.7% Event F1** 🚀 |
| **SVM-RBF** | `0.288` / `0.561` / `46.7%` | `0.537` / `0.679` / `75.8%` | **`0.529` / `0.686` / `75.0%`** | **+24.1% Win F1, +28.3% Event Recall** 🚀 |
| **CNN-GRU** | `0.471` / `0.634` / `70.0%` | `0.516` / `0.634` / `83.3%` | **`0.563` / `0.634` / `83.3%`** | **+9.2% Win F1, +13.3% Event Recall** |
| **CNN-BiGRU** | `0.383` / `0.550` / `50.8%` | `0.464` / `0.609` / `75.0%` | **`0.494` / `0.616` / `76.7%`** | **+11.1% Win F1, +25.9% Event Recall** |

#### Sorotan Kasus Ekstrem: Dilatih di `Lab + Corridor` ($\bar{A} \approx 18$), Diuji di `Office` ($\bar{A} \approx 56$)
- **Tanpa Normalisasi (`NONE`):**
  - `Random Forest` dan `SVM-RBF` mengalami kegagalan total dengan **Window F1 = `0.015`** (hanya mendeteksi 2 dari 238 window jatuh!), sedangkan `CNN-GRU` jatuh ke **Window F1 = `0.229`**.
- **Dengan `RUNNING_GLOBAL`:**
  - **`1D-CNN`** melonjak ke **Window F1 = `0.732`** dan **Event Recall = `100.0%` (40/40 kejadian jatuh terdeteksi sempurna)**.
  - **`Random Forest`** melompat dari F1 `0.015` menjadi **`0.586`** (**Event F1 = `0.773`**, Precision = `82.9%`, hanya 6 false alarm dari 69 trial non-fall).
  - **`SVM-RBF`** melompat dari F1 `0.015` menjadi **`0.541`** (**Event Recall = `80.0%`**).

---

## 4. Daftar Perubahan Kode & File di Repository

1. **[`live_continuous/stream.py`](live_continuous/stream.py):**
   - Menambahkan parameter `norm_mode: str = "none"` (`"running_global"`, `"startup_global"`, `"per_subcarrier"`, `"none"`) dan `a_ref: float = 20.0` pada `StreamPreprocessor`.
   - Menyimpan `self.init_baseline` saat warmup 0.5 detik selesai, dan menghitung normalisasi amplitudo secara *real-time* sebelum masuk ke filter biquad Butterworth 10 Hz.
2. **[`live_continuous/artifacts/norm_running_global/`](live_continuous/artifacts/norm_running_global/):**
   - Mengekspor ke-5 artefak model NumPy murni (`cnn_gru`, `cnn_only`, `bigru`, `rf`, `svm`) beserta `manifest.json` dan `weights.npz` yang telah dilatih pada dataset `running_global`.
3. **[`run_live_multimodel.py`](run_live_multimodel.py):**
   - Menjadikan `--norm-mode running_global` dan artefak `live_continuous/artifacts/norm_running_global/*` sebagai konfigurasi default untuk deteksi *live* 5 model sekaligus di laptop (`COM13`).
   - Menampilkan status inline satu baris (`\r`) per model dengan kotak indikator alarm masing-masing dan ambang batas `--threshold 0.70`.
   - Tetap menyediakan opsi `--norm-mode none` untuk fallback ke artefak model lama (`MODELS_CONFIG_LEGACY`).
4. **Skrip Eksperimen & Reproduksibilitas (`scratch/`):**
   - `scratch/build_norm_datasets.py` — Membangun ulang dataset `.npz` berlabel manual (`3003 window × 150 × 56`) untuk seluruh mode normalisasi.
   - `scratch/evaluate_all_norm_and_models.py` & `scratch/amplitude_norm_benchmark_results.json` — Pipeline benchmark otomatis untuk *Pooled Split* dan *Leave-One-Room-Out* beserta hasil lengkap dalam format JSON.

---

## 5. Cara Menjalankan Sistem Live dengan Normalisasi Amplitudo Baru

```powershell
# Menjalankan 5 model sekaligus dengan normalisasi RUNNING_GLOBAL (Default) dan threshold 0.70:
C:\Users\ASUS\miniconda3\python.exe run_live_multimodel.py --port COM13

# Opsi tambahan jika ingin mencoba mode STARTUP_GLOBAL atau kembali ke model lama (NONE):
C:\Users\ASUS\miniconda3\python.exe run_live_multimodel.py --port COM13 --norm-mode startup_global
C:\Users\ASUS\miniconda3\python.exe run_live_multimodel.py --port COM13 --norm-mode none
```
