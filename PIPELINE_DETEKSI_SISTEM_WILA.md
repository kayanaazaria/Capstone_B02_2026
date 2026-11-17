# SPESIFIKASI TEKNIK PIPELINE DETEKSI JATUH BERBASIS WI-FI CSI
**Sistem Deteksi Jatuh Pasif Tanpa Kamera dan Tanpa Wearable (WiLA / ASTURO)**  
*Dokumen Rekayasa Sistem: Dari Akuisisi Sinyal Radio hingga Aktuasi Alarm & Telemetri*

---

> [!IMPORTANT]
> **Karakteristik Desain Operasional**: Pipeline ini dirancang dengan prinsip **latensi ultra-rendah (*instant zero-delay*)**. Verifikasi pasca-benturan (*stillness*) ditiadakan dari alur keputusan utama, sehingga sistem menghasilkan respon deteksi instan dengan rata-rata latensi **0,70 detik** (median 0,357 detik) setelah benturan fisik ke lantai, memenuhi standar keselamatan darurat medis (< 3,0 detik).

---

## DAFTAR ISI
1. [Arsitektur Sistem Tingkat Tinggi](#1-arsitektur-sistem-tingkat-tinggi)
2. [Diagram Alir Pipeline End-to-End](#2-diagram-alir-pipeline-end-to-end)
3. [Tahap 1: Akuisisi Gelombang Radio & Ekstraksi CSI](#tahap-1-akuisisi-gelombang-radio--ekstraksi-csi-esp32-c6)
4. [Tahap 2: Resampling & Kondisioning Sinyal Kausal](#tahap-2-resampling--kondisioning-sinyal-kausal-dsp)
5. [Tahap 3: Segmentasi Jendela Geser (*Sliding Windowing*)](#tahap-3-segmentasi-jendela-geser-sliding-windowing)
6. [Tahap 4: Gerbang Kualitas Sinyal Instan (*Cascaded Quality Gates*)](#tahap-4-gerbang-kualitas-sinyal-instan-cascaded-quality-gates)
7. [Tahap 5: Inferensi Model Deep Learning (1D-CNN + GRU)](#tahap-5-inferensi-model-deep-learning-1d-cnn--gru)
8. [Tahap 6: Logika Keputusan Alarm & Cooldown Instan](#tahap-6-logika-keputusan-alarm--cooldown-instan)
9. [Tahap 7: Aktuasi Ganda Hardware & Telemetri Real-Time](#tahap-7-aktuasi-ganda-hardware--telemetri-real-time)
10. [Tabel Rekapitulasi Parameter & Formula Matematis](#10-tabel-rekapitulasi-parameter--formula-matematis)

---

## 1. ARSITEKTUR SISTEM TINGKAT TINGGI

Sistem WiLA / ASTURO terbagi menjadi tiga lapisan (*3-layer edge architecture*):
1. **Sensing Layer (Node Transceiver)**: Sepasang mikrokontroler **NanoESP32-C6** yang membentuk tautan nirkabel point-to-point via protokol **ESP-NOW** pada pita frekuensi 2,4 GHz.
2. **Edge Computing Layer (Node Pemrosesan Lokal)**: Komputer papan tunggal (*Single Board Computer*) **Orange Pi Zero LTS** (prosesor Allwinner H3 Quad-Core ARM Cortex-A7 @ 1.2 GHz, RAM 512 MB) yang menjalankan pipeline DSP dan inferensi model deep learning secara lokal tanpa ketergantungan internet/cloud.
3. **Actuation & Telemetry Layer (Keluaran)**: Modul buzzer piezoelektrik aktif yang terhubung ke pin GPIO hardware SBC, serta antarmuka pemantauan lokal berbasis WebSocket streaming (`ws://127.0.0.1:8765`).

```
┌─────────────────┐       Wi-Fi 802.11n (2.4 GHz)       ┌─────────────────┐
│ Transmitter TX  │ ══════════════════════════════════> │ Receiver RX     │
│ (NanoESP32-C6)  │            Zona Fresnel             │ (NanoESP32-C6)  │
└─────────────────┘                                     └────────┬────────┘
                                                                 │ Serial UART (921600 bps)
                                                                 ▼
                                                        ┌─────────────────┐
                                                        │ Edge Processor  │
                                                        │ (Orange Pi Zero)│
                                                        └────────┬────────┘
                                           ┌─────────────────────┴─────────────────────┐
                                           ▼                                           ▼
                                ┌─────────────────────┐                     ┌─────────────────────┐
                                │ Buzzer Hardware     │                     │ Web Dashboard       │
                                │ (GPIO Pin PA7)      │                     │ (WebSocket Port 8765│
                                └─────────────────────┘                     └─────────────────────┘
```

---

## 2. DIAGRAM ALIR PIPELINE END-TO-END

```mermaid
flowchart TD
    A["TX: Broadcast Paket ESP-NOW (2.4 GHz)"] --> B["RX: Callback CSI (esp_wifi_set_csi_rx_cb)"]
    B --> C["Parsing I/Q & Hitung Amplitudo Linier: hypot(I, Q)"]
    C --> D["Seleksi 56 Subcarrier Aktif (Buang 8 Guard/Null Band)"]
    D --> E["Transmisi Serial UART ke Orange Pi (921.600 bps)"]
    
    subgraph S1["Kondisioning Sinyal Kausal (Orange Pi Zero)"]
        E --> F["Pemeriksaan Jeda Paket & Resampling Kausal 100 Hz"]
        F --> G["Detrending Baseline DC: Kausal EMA (tau = 3.0s)"]
        G --> H["Low-Pass Filter: Butterworth Orde 4 (Cutoff = 10.0 Hz)"]
        H --> I["Normalisasi Amplitudo: Running Global (A_ref = 20.0)"]
    end
    
    subgraph S2["Segmentasi Jendela & Inferensi Deep Learning"]
        I --> J["Sliding Windowing: 1,5 detik (150 sampel × 56 kanal, Stride 0,25s)"]
        J --> N["Model 1D-CNN + GRU (82.627 Parameter)"]
        N --> O["Aktivasi Sigmoid -> Probabilitas Jatuh: P(fall)"]
    end
    
    subgraph S3["Cascaded DSP Safety Gate & Audit Telemetri"]
        O --> P{"P(fall) >= Ambang Dasar (0.70)?"}
        P -- "TIDAK" --> L["Monitoring / Aktivitas Normal"]
        P -- "YA" --> K{"Evaluasi Gerbang Penekan (DSP Cascaded Gate)"}
        K -- "P(fall) < CFAR Adaptive Threshold" --> S_CFAR["Suppressed: cfar_shield"]
        K -- "PC1 Ratio > 0.88 (Gerakan Teratur/Jalan)" --> S_PCA["Suppressed: pca_gate"]
        K -- "P2P < 10.5 (Ambang Bawah Benturan)" --> S_P2P["Suppressed: p2p_floor"]
        K -- "Interval < Cooldown 7.0s" --> S_CD["Suppressed: cooldown"]
        S_CFAR --> S_LOG["Log Telemetri Forensik CSV: suppressed_by"]
        S_PCA --> S_LOG
        S_P2P --> S_LOG
        S_CD --> S_LOG
        S_LOG --> L
        K -- "Lolos Seluruh Gerbang Filter" --> Q["JATUH TERKONFIRMASI! (Latensi: 0,70s)"]
    end
    
    subgraph S4["Aktuasi Ganda"]
        Q --> R["Buzzer Hardware GPIO PA7 (Pulsed Alarm Bip 1,5s)"]
        Q --> S["WebSocket Telemetri JSON -> Banner Merah Web Dashboard"]
    end
```

---

## TAHAP 1: AKUISISI GELOMBANG RADIO & EKSTRAKSI CSI (ESP32-C6)

1. **Mekanisme Transmisi Nirkabel**:
   - Node Transmitter (TX) memancarkan paket broadcast radio Wi-Fi 802.11n pada *channel* tetap (2.412 GHz, Bandwidth 20 MHz) dengan laju target 100 paket per detik.
   - Menggunakan protokol tanpa koneksi **ESP-NOW** untuk menghilangkan overhead handshake TCP/IP dan menjaga latensi transmisi $< 1\text{ ms}$.
2. **Ekstraksi Sinyal CSI di Receiver (RX)**:
   - Node Receiver (RX) mengaktifkan fungsi penangkap CSI berbasis kernel driver:
     ```c
     esp_wifi_set_csi_rx_cb(&csi_rx_callback, NULL);
     ```
   - Setiap paket membawa matriks Channel State Information untuk 64 subcarrier OFDM.
3. **Perhitungan Amplitudo Euclidean**:
   - Sinyal CSI direpresentasikan dalam domain kompleks: $H_k = I_k + jQ_k$.
   - Amplitudo dihitung murni sebagai norma Euclidean linier:
     $$A_k = \sqrt{I_k^2 + Q_k^2} = \text{hypot}(I_k, Q_k)$$
   - **Satuan**: Nilai ADC mentah linier (*raw linear magnitude ADC counts*). **Tidak ada konversi logaritmik atau desibel ($20\log_{10} A$)**.
4. **Pemilihan Subcarrier Valid (56 Kanal)**:
   - Dari 64 subcarrier FFT, 8 subcarrier dibuang karena merupakan *guard carriers* dan *DC null carrier*:
     $$\text{SKIP\_IDX} = \{0, 1, 2, 3, 32, 61, 62, 63\}$$
   - Vektor keluaran menghasilkan tepat **56 subcarrier aktif** ($\text{VALID\_IDX} = 0 \dots 55$).
5. **Transmisi Antarmuka Serial**:
   - Vektor 56 amplitudo dikemas ke dalam frame serial terkompresi dan dikirim ke Orange Pi Zero via antarmuka UART dengan baudrate **921.600 bps**.

---

## TAHAP 2: RESAMPLING & KONDISIONING SINYAL KAUSAL (DSP)

Tahap ini dijalankan secara *real-time* di Orange Pi Zero LTS (`live_continuous/stream.py`):

1. **Pemeriksaan Kontinuitas & Resampling Kausal (100 Hz)**:
   - Sinyal paket Wi-Fi di dunia nyata mengalami fluktuasi kedatangan (*packet arrival jitter*).
   - Sistem mencatat selisih waktu antar-paket $\Delta t = t_n - t_{n-1}$.
   - Jika $\Delta t \le 150\text{ ms}$: dilakukan **Interpolasi Linier 1D Kausal** untuk memetakan paket secara presisi ke grid waktu seragam $F_s = 100\text{ Hz}$ ($\Delta t = 10\text{ ms}$).
   - Jika $\Delta t > 1.0\text{ detik}$ (*network outage*): buffer internal dibersihkan total (*reset state*).
2. **Penghilangan Komponen DC (Causal Exponential Moving Average - EMA)**:
   - Fluktuasi statis ruangan dan pergeseran baseline frekuensi radio dihilangkan menggunakan EMA rekursif:
     $$\mu_k(t) = (1 - \alpha)\mu_k(t-1) + \alpha \cdot A_k(t)$$
     $$\alpha = \frac{1}{F_s \cdot \tau} = \frac{1}{100 \times 3,0} \approx 0,00333$$
   - Sinyal setelah detrending:
     $$X_{k,\text{detrend}}(t) = A_k(t) - \mu_k(t)$$
3. **Penyaringan Frekuensi Rendah (Butterworth Orde 4)**:
   - Untuk membuang derau elektromagnetik non-biologis di atas pita gerak manusia, sinyal dilewatkan ke filter **Low-Pass Butterworth Orde 4**:
     - Arsitektur: 2 Biquad Sections (Second-Order Sections - SOS) Direct Form II Kausal.
     - Frekuensi Cutoff: $f_c = 10,0\text{ Hz}$.
     - Persamaan Biquad:
       $$y_k[n] = b_0 x_k[n] + b_1 x_k[n-1] + b_2 x_k[n-2] - a_1 y_k[n-1] - a_2 y_k[n-2]$$
   - *Catatan Rekayasa*: Penggunaan filter non-kausal ganda (`filtfilt`) **dilarang keras** karena membutuhkan sampel masa depan yang mustahil tersedia pada eksekusi streaming *real-time*.
4. **Normalisasi Amplitudo (Running Global Z-Score)**:
   - Menghilangkan variasi penguatan otomatis (*Automatic Gain Control* - AGC) dari chip Wi-Fi secara adaptif:
     $$z_{i,k} = \frac{x_{i,k} - \mu_{\text{running}}}{\sigma_{\text{running}} + 10^{-6}}$$
     di mana $\mu_{\text{running}}$ dan $\sigma_{\text{running}}$ dihitung adaptif lintas 56 subcarrier.

---

## TAHAP 3: SEGMENTASI JENDELA GESER (*SLIDING WINDOWING*)

- **Panjang Window ($W$)**: **$1,5\text{ detik}$** ($150\text{ sampel}$ pada $F_s = 100\text{ Hz}$).
  - *Justifikasi*: Rentang fase kinematika jatuh (dari kehilangan keseimbangan / *initiation* hingga menghantam lantai / *impact*) secara klinis tuntas dalam kurun waktu $0,8 - 1,2\text{ detik}$. Window $1,5\text{ detik}$ mencakup seluruh siklus benturan tanpa menyerap derau berlebih.
- **Pergeseran Stride ($S$)**: **$0,25\text{ detik}$** ($25\text{ sampel}$).
  - *Justifikasi*: Memberikan resolusi temporal tinggi dengan mengevaluasi kondisi ruangan **4 kali per detik (4 Hz)**.
- **Bentuk Tensor Keluaran**: Setiap langkah hop menghasilkan matriks berukuran:
  $$\mathbf{X}_{\text{window}} \in \mathbb{R}^{150 \times 56}$$
  (150 langkah baris waktu $\times$ 56 kolom kanal subcarrier).

---

## TAHAP 4: GERBANG KUALITAS SINYAL INSTAN (*CASCADED QUALITY GATES*)

Sebelum matriks tensor dimasukkan ke dalam model AI, window dievaluasi melalui 3 filter fisika berkecepatan mikrodetik (0 ms penundaan):

1. **Peak-to-Peak (P2P) Floor Gate**:
   - Menghitung rentang dispersi amplitudo mentah pada window:
     $$\Delta A = \max_{t,k}(X_{\text{raw}}) - \min_{t,k}(X_{\text{raw}})$$
   - Jika $\Delta A < 10,5$: ruangan dipastikan hening/tanpa gerakan manusia $\rightarrow$ inferensi model di-*bypass* untuk menjaga temperatur dan beban CPU Orange Pi.
2. **PCA Spatial Variance Gate**:
   - Menguji dekomposisi nilai singular (SVD) dari matriks deviasi subcarrier:
     $$\mathbf{X} - \bar{\mathbf{X}} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^T, \quad \text{PC1 Ratio} = \frac{s_1^2}{\sum_{j=1}^{K} s_j^2}$$
   - Jika $\text{PC1 Ratio} > 0,88$: fluktuasi sinyal terbukti terkonsentrasi pada satu mode global akibat gangguan interferensi pemancar router $\rightarrow$ dibatalkan (*suppressed*).
3. **CFAR Shield (Ambang Batas Dinamis)**:
   - Menghitung rata-rata energi derau latar belakang ($\bar{P}_{\text{bg}}$) dalam rentang $6,0\text{ detik}$ terakhir:
     $$\theta_{\text{dyn}} = \theta_{\text{base}} + \alpha_{\text{cfar}} \cdot \min\left(\max\left(\frac{\bar{P}_{\text{bg}} - 8,0}{10,0}, 0\right), 0,25\right)$$
   - Mengeliminasi alarm palsu akibat dinamika ruangan yang tiba-tiba berderau.

---

## TAHAP 5: INFERENSI MODEL DEEP LEARNING (1D-CNN + GRU)

Matriks ternormalisasi `(150, 56)` dievaluasi oleh arsitektur hibrida berbobot **82.627 parameter** (`ml_model/model.py`), dieksekusi melalui pustaka *Pure NumPy* (`weights.npz`) tanpa membutuhkan runtime PyTorch/TensorFlow:

```
Input Matriks: (B, 150, 56) ──[Transpose]──> (B, 56, 150)
                      │
                      ▼
[Conv1D Block 1] : in=56, out=64, Kernel=5, Pad=2, Stride=1  ──> (B, 64, 150)
                   BatchNorm1d + ReLU + MaxPool1d(2) + Dropout(0.3) ──> (B, 64, 75)
                      │
                      ▼
[Conv1D Block 2] : in=64, out=128, Kernel=3, Pad=1, Stride=1 ──> (B, 128, 75)
                   BatchNorm1d + ReLU + MaxPool1d(2) + Dropout(0.3) ──> (B, 128, 37)
                      │
                      ▼
[GRU Layer]      : in=128, hidden=64, 1 Layer, batch_first=True ──> Last Step: (B, 64)
                      │
                      ▼
[Dense Head]     : Linear(64, 32) + ReLU + Dropout(0.3) ──> (B, 32)
                   Linear(32, 1) ──> Raw Logit z
                      │
                      ▼
[Fungsi Sigmoid] : P(fall) = 1 / (1 + exp(-z)) ──> Probabilitas [0.0, 1.0]
```

- **Jumlah Parameter**:
  - Total Parameter: **82.627 parameter**.
  - Parameter Trainable: **82.241 parameter**.
  - Parameter Non-Trainable (BatchNorm running buffers): **386 parameter**.

---

## TAHAP 6: LOGIKA KEPUTUSAN ALARM & COOLDOWN INSTAN

Keputusan diambil seketika pada akhir jendela geser tanpa ada penundaan observasi masa depan:

1. **Aturan Evaluasi Ambang Batas**:
   $$\text{Trigger} = \begin{cases} 
   \text{TRUE}, & \text{jika } P(\text{fall}) \ge \theta_{\text{dyn}} \quad (\text{Threshold Default: } 0,70 \text{ atau } 0,85) \\
   \text{FALSE}, & \text{lainnya}
   \end{cases}$$
2. **Peredam Alarm Berulang (*Dynamic Cooldown*)**:
   - Jika $\text{Trigger} = \text{TRUE}$, sistem memeriksa waktu terhadap insiden alarm terakhir:
     $$\Delta t = t_{\text{current}} - t_{\text{last\_alarm}}$$
   - **Kondisi Alarm Dikonfirmasi**:
     $$\text{ALARM\_FIRED} = (\text{Trigger} == \text{TRUE}) \quad \mathbf{AND} \quad (\Delta t \ge 7,0\text{ detik})$$
   - Jika $\Delta t < 7,0\text{ detik}$, alarm ditekan (*cooldown suppressed*) untuk mencegah pemicuan bunyi beruntun saat korban masih terkapar di lantai.
3. **Karakteristik Latensi**:
   - Karena keputusan dieksekusi instan pada window benturan:
     $$\text{Rata-rata Latensi Deteksi ke Titik Benturan} = \mathbf{0,70\text{ detik}} \quad (\text{Median } \mathbf{0,357\text{ detik}})$$

---

## TAHAP 7: AKTUASI GANDA HARDWARE & TELEMETRI REAL-TIME

Ketika status $\text{ALARM\_FIRED}$ terpenuhi, sistem secara bersamaan mengeksekusi dua aktuasi:

1. **Aktuasi Buzzer Fisik GPIO (Orange Pi Zero LTS)**:
   - Menjalankan thread asinkron (*non-blocking thread*):
     ```python
     threading.Thread(target=_worker_buzzer, daemon=True).start()
     ```
   - Mengaktifkan pin GPIO hardware **`PA7`** (Pin fisik 12 pada header Orange Pi Zero LTS) dengan pola pulsa peringatan cepat:
     - Pola Bip: 3 pulsa (*beep-on* 0,15s, *beep-off* 0,08s).
     - Durasi Total: $\approx 1,5\text{ detik}$.
     - Driver: Subsistem `OPi.GPIO` dengan fallback otomatis ke Linux Sysfs (`/sys/class/gpio/gpio7/value`).
2. **Streaming Telemetri JSON via WebSocket**:
   - Server WebSocket lokal (`ws://127.0.0.1:8765`) menembakkan payload terstruktur ke antarmuka web:
     ```json
     {
       "type": "alarm",
       "t": 172.45,
       "fall_no": 1,
       "prob": 0.942,
       "threshold": 0.70,
       "message": "JATUH TERKONFIRMASI! (#1)"
     }
     ```
   - Antarmuka web (`asturo_stage_obs.html`) secara instan mengubah status visual menjadi **`[ALARM: JATUH TERKONFIRMASI]`** berkedip merah dan merekam stempel waktu insiden.

---

## 10. TABEL REKAPITULASI PARAMETER & FORMULA MATEMATIS

| Tahap Pipeline | Parameter Kunci | Nilai Operasional | Persamaan / Formula Matematis |
|---|---|---|---|
| **Akuisisi** | Subcarrier Aktif | 56 Kanal | $A_k = \sqrt{I_k^2 + Q_k^2}$ |
| **Akuisisi** | Baudrate Serial UART | 921.600 bps | Transmisi biner 56 byte/frame |
| **Preprocessing** | Frekuensi Resampling | $100\text{ Hz}$ ($\Delta t = 10\text{ ms}$) | Interpolasi Linier 1D Kausal |
| **Preprocessing** | Konstanta Waktu EMA | $\tau = 3,0\text{ s}$ | $\alpha = \frac{1}{F_s \cdot \tau} = \frac{1}{300} \approx 0,00333$ |
| **Preprocessing** | Cutoff Filter Butterworth | $f_c = 10,0\text{ Hz}$ (Orde 4) | Biquad SOS Direct Form II Kausal |
| **Preprocessing** | Normalisasi | Running Global | $z = \frac{X - \mu}{\sigma + 10^{-6}}$ |
| **Windowing** | Ukuran Jendela | $1,5\text{ s}$ ($150\text{ sampel}$) | Tensor $\mathbf{X} \in \mathbb{R}^{150 \times 56}$ |
| **Windowing** | Stride (Laju Evaluasi) | $0,25\text{ s}$ ($4\text{ Hz}$) | Hop interval 25 sampel |
| **Quality Gate** | Ambang P2P Floor | $\text{P2P} \ge 10,5$ | $\Delta A = \max(X) - \min(X)$ |
| **Quality Gate** | Ambang Batas PCA | $\text{PC1 Ratio} \le 0,88$ | $\text{PC1 Ratio} = s_1^2 / \sum s_j^2$ |
| **Quality Gate** | Ambang CFAR Radar | $\alpha_{\text{cfar}} = 0,80$, Win 6,0s | $\theta_{\text{dyn}} = \theta_{\text{base}} + \Delta \theta_{\text{noise}}$ |
| **Model AI** | Arsitektur & Parameter | 1D-CNN + GRU (82.627) | Conv1D(64, k5) $\rightarrow$ Conv1D(128, k3) $\rightarrow$ GRU(64) $\rightarrow$ Dense(32) $\rightarrow$ Dense(1) |
| **Model AI** | Fungsi Aktivasi Output | Sigmoid | $P(\text{fall}) = \frac{1}{1 + e^{-z}}$ |
| **Keputusan** | Threshold Probabilitas | $\theta = 0,70$ (atau $0,85$) | $\text{Condition}: P(\text{fall}) \ge \theta_{\text{dyn}}$ |
| **Keputusan** | Timer Cooldown | $T_{\text{cooldown}} = 7,0\text{ detik}$ | $\Delta t = t - t_{\text{last\_alarm}} \ge 7,0\text{ s}$ |
| **Aktuasi** | Pin Buzzer Hardware | Pin PA7 (Pin fisik 12) | Asynchronous Multi-threading Pulsed Mode |
| **Aktuasi** | Port WebSocket | Port 8765 | JSON Telemetry Protocol |
| **Performa** | Rata-rata Latensi Respon | **0,70 Detik** (Median 0,357s) | Titik Benturan Lantai $\rightarrow$ Alarm Aktif |
| **Performa** | Event Recall Lapangan | **85,7% – 95,0%** | $\text{Recall} = \frac{\text{TP}}{\text{TP} + \text{FN}}$ (FNR: 14,3%) |

---
*Dokumen ini merupakan spesifikasi implementasi resmi untuk Laporan Tugas Akhir / Capstone B02 (WiLA / ASTURO).*
