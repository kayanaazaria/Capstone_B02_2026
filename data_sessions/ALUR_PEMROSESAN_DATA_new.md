# Alur Pemrosesan Replay — dari CSV Rekaman sampai Keputusan "Jatuh: YA / TIDAK"

Dokumen ini menjelaskan **tahapan replay** yang dipakai pada pengujian ≥50 event (hasil **45/52 = 86,5%**). Konfigurasinya: **satu model CNN-GRU `all_rooms_revised/seed_42` (tanpa latih ulang), threshold 0,48 (indeks Youden dari data validasi trial), cooldown 4 s**. Bagian **ML** (preprocessing, model, dan keputusan alarm) dijabarkan beserta perhitungannya.

- **Sumber angka:** kode repo ini dan data asli.
  - kode: `live_continuous/packets.py`, `stream.py`, `model.py`, `run.py`, `score_events.py`
  - artefak `live_continuous/artifacts/all_rooms_revised/seed_42`
- **Dokumen terkait:** `TAHAPAN_PENGUJIAN_50_new.md`, `data_pengujian_50.ipynb`, `event_report_50_new.json`.

## Ringkasan tahapan replay

| # | Tahap | Kode | Masuk → Keluar |
|---|---|---|---|
| 1 | Baca CSV rekaman | `packets.read_csv` | CSV → paket (timestamp, seq, rssi, 56 amplitudo) |
| 2 | Rapikan timestamp | `packets.unwrap_timestamps` | waktu 32-bit → waktu kontinu |
| 3 | Ukur laju sampel & interpolasi ke grid seragam | `stream.py` | paket tak rata → sampel tiap 1/fs |
| 4 | Hapus baseline (EMA kausal, τ = 3 s) | `stream.py` | amplitudo → perubahan akibat gerakan |
| 5 | Low-pass Butterworth orde 4, 10 Hz | `stream.py` | → sinyal halus |
| 6 | Windowing 1,5 s, geser 0,25 s | `stream.py` | → matriks 150 × 56 |
| 7 | Quality gate | `stream.py` | → window valid / ditolak |
| 8 | Model 1D CNN + GRU | `model.py` | 150 × 56 → probabilitas jatuh p |
| 9 | Keputusan alarm (threshold 0,48, cooldown 4 s) | `score_events.py` | p → **YA / TIDAK** |
| 10 | Penilaian per-event | `score_events.py` | alarm vs label → recall, FNR, false alarm, latensi |

Tahap 1–8 dijalankan oleh satu perintah, dengan hasil per window di `pred_arv_seed42.csv`:

```bash
python -m live_continuous.run --replay <csv_rekaman> --model live_continuous/artifacts/all_rooms_revised/seed_42 --output pred_arv_seed42.csv
```

Tahap 9–10 dijalankan oleh perintah kedua:

```bash
python -m live_continuous.score_events --predictions pred_arv_seed42.csv --events events.csv --threshold 0.48 --cooldown-sec 4 --detection-delay-sec 2 --output event_report_arv_seed42_new.json
```

---

## Tahap 1 — Membaca CSV rekaman

Data replay adalah file CSV hasil rekaman ESP32: TX mengirim 100 paket/detik di kanal 13, dan RX mencatat CSI tiap paket. Setiap baris berisi:

```
timestamp_us, seq, rssi, sc_000, sc_001, ..., sc_055
```

- `sc_000 … sc_055` adalah **amplitudo 56 subcarrier**. Saat perekaman, CSI asli 64 subcarrier berupa pasangan (imajiner, real) diubah menjadi amplitudo:
  ```
  A = √(imajiner² + real²)
  ```
  Subcarrier indeks 0–3, 32, dan 61–63 (guard band dan DC) dibuang, sehingga tersisa 56.
- Baris yang rusak atau terpotong dilewati.
- Contoh paket pertama sesi `office_room/2026-10-26_person_m_continuous_01`: `seq = 46317`, `rssi = −80 dBm`, amplitudo 5 kanal pertama `[6,083; 7,000; 4,123; 5,000; 15,000]`.

## Tahap 2 — Merapikan timestamp

Timer ESP32 adalah bilangan 32-bit dalam mikrodetik, sehingga berputar ulang setiap 2³² µs ≈ 71,6 menit. Setiap kali terjadi putaran, ditambahkan offset 2³² supaya waktu terus naik. Kalau timestamp mundur lebih dari 1 detik tanpa putaran (ESP ter-reset), replay dihentikan.

---

## BAGIAN ML — PREPROCESSING (Tahap 3–7)

Preprocessing ini **kausal**: setiap sampel hanya memakai sampel sekarang dan sebelumnya. Parameternya sama dengan saat model dilatih (`dc_ema_tau_sec = 3.0`, `butterworth_order = 4`, `butterworth_cutoff_hz = 10.0`, `window_sec = 1.5`, `stride_sec = 0.25`, `target_samples = 150`, tanpa normalisasi amplitudo).

### Tahap 3 — Estimasi laju sampel & interpolasi ke grid seragam

**a. Laju sampel** dari paket-paket 2 detik pertama:

```
fs = 1.000.000 / median(Δt_µs)
```

| Sesi | fs terukur | Sampel per window (1,5 s) | Stride (0,25 s) |
|---|---|---|---|
| `office_room/..._m_continuous_01` | 100,000 Hz | 150 | 25 sampel |
| `lab_n208/2026-10-24_..._01` | 100,000 Hz | 150 | 25 sampel |
| `bedroom/2026-10-09_..._continuous` | 90,913 Hz | int(1,5 × 90,913) = 136 | int(0,25 × 90,913) = 22 sampel (0,242 s) |

**b. Penolakan paket.** Paket ditolak bila amplitudonya NaN/inf, atau bila timestamp-nya tidak lebih besar dari paket sebelumnya.

**c. Putus koneksi.** Bila jeda antar-paket > 1 detik, seluruh state (baseline, filter, window) di-reset. Celah tidak diisi data karangan.

**d. Interpolasi linear** ke grid `g = t₀ + n·(1/fs)`, di antara paket sebelumnya (t₁, x₁) dan paket sekarang (t₂, x₂):

```
x(g) = x₁ + (g − t₁) / (t₂ − t₁) · (x₂ − x₁)        (dihitung untuk ke-56 kanal)
```

### Tahap 4 — Penghapusan baseline (EMA kausal, τ = 3 s)

**a. Baseline awal:** rata-rata 0,5 detik pertama, yaitu `int(0,5 · fs) = 50` sampel pada 100 Hz:

```
b₀ = (1/50) · Σ x₁…x₅₀            (per kanal)
```

**b. Pembaruan baseline tiap sampel:**

```
α  = 1 / (fs · τ) = 1 / (100 · 3) = 0,003333      (bedroom 90,913 Hz → α = 0,003667)
bₙ = α · xₙ + (1 − α) · bₙ₋₁
yₙ = xₙ − bₙ
```

Baseline butuh ±300 sampel (3 detik) untuk mengikuti 63% perubahan level. Gerakan cepat seperti jatuh (< 1 detik) tetap tampak di `yₙ`, sedangkan level statis ruangan dan pergeseran lambat perlahan hilang.

### Tahap 5 — Low-pass Butterworth orde 4, frekuensi potong 10 Hz

Dibangun dengan transformasi bilinear menjadi **dua biquad**.

**a. Rumus koefisien.**

```
k = tan(π · fc / fs) = tan(π · 10 / 100) = 0,324920
Q₁ = 0,541196 ,  Q₂ = 1,306563
norm = 1 / (1 + k/Q + k²)
b₀ = k² · norm ,  b₁ = 2 · b₀ ,  b₂ = b₀
a₁ = 2 · (k² − 1) · norm ,  a₂ = (1 − k/Q + k²) · norm
```

**b. Hasil pada fs = 100 Hz.**

| Biquad | b₀ | b₁ | b₂ | a₁ | a₂ |
|---|---|---|---|---|---|
| 1 (Q₁) | 0,06189 | 0,12377 | 0,06189 | −1,04860 | 0,29614 |
| 2 (Q₂) | 0,07796 | 0,15591 | 0,07796 | −1,32091 | 0,63274 |

Koefisiennya sudah dicek terhadap `scipy.signal.butter(4, 10, fs=100, output='sos')`: penyebutnya sama persis, dan hasil kali gain-nya sama (0,06189 × 0,07796 = 0,004825). Penguatan pada 0 Hz bernilai 1.

**c. Perhitungan per sampel** (Direct Form II Transposed, state awal nol), dengan `u` = masukan:

```
out = b₀·u + s₀
s₀  = b₁·u − a₁·out + s₁
s₁  = b₂·u − a₂·out
```

Keluaran biquad 1 menjadi masukan biquad 2.

### Tahap 6 — Windowing

```
panjang window = int(1,5 · fs)  = 150 sampel   (1,5 detik)
stride         = int(0,25 · fs) = 25 sampel    (0,25 detik → 4 window per detik)
```

Bila fs ≠ 100 Hz (misalnya bedroom: 136 sampel), window di-resample linear ke tepat 150 titik:

```
posisi_i = i · (136 − 1)/(150 − 1) ,   i = 0…149
X[i] = x[⌊posisi_i⌋] · (1 − frac) + x[⌈posisi_i⌉] · frac
```

**Hasil tiap window: matriks X berukuran 150 (waktu) × 56 (kanal).**

### Tahap 7 — Quality gate

Dihitung dari **paket asli** di dalam rentang window:

```
laju     = jumlah paket dalam window / 1,5 s     ≥ 30 paket/s   (≥ 45 paket dalam 1,5 s)
jeda_max = jeda terbesar antar-paket             ≤ 0,15 s
```

- **Lolos:** `quality = ok`, window diberikan ke model.
- **Gagal:** `packet_rate` atau `packet_gap`. Window tidak diberikan ke model dan **otomatis TIDAK**.

Contohnya, sesi lab N208 `_03`, `_04a`, `_04b`, `_05a`, `_05b` hanya 3–16% window-nya yang lolos, sehingga jatuh di sesi itu tidak terdeteksi dan sesinya tidak dipakai.

---

## BAGIAN ML — MODEL 1D CNN + GRU (Tahap 8)

### 8.1 Model dan data latihnya

| | Nilai |
|---|---|
| Artefak | `live_continuous/artifacts/all_rooms_revised/seed_42` (bobot diverifikasi SHA-256 saat dimuat); model yang sudah ada di repo, **tidak dilatih ulang** |
| Rekaman pelatihan | `ml_model/experiments/all_rooms_revised/` (`config.json`, `training_log.csv`, `split_assignments.csv`) |
| Data latih (hanya trial) | `lab_n207_15win_cutoff10_revised` (jatuh < 1,2 s dianotasi ulang), `corridor_m_15win_cutoff10`, `office_f_15win_cutoff10`, `office_m_15win_cutoff10` |
| Split | 80% latih / 20% validasi per sesi (split seed 42) |
| Pelatihan | AdamW lr 0,001, weight decay 0,0001, 30 epoch, batch 64, CosineAnnealing, `pos_weight` = 3,993, seed 42 |
| Hasil validasi | best epoch 22, val loss 0,428; pada threshold 0,48: recall jatuh 0,927, spesifisitas 0,848, presisi 0,600 |
| Scaler | μ_c −0,394…0,418 ; σ_c 9,12…14,51 |

**`pos_weight`** adalah bobot kesalahan pada kelas jatuh dalam fungsi loss saat pelatihan, yaitu n_negatif / n_positif di data latih:

```
Loss = −[ pos_weight · y · log σ(z) + (1 − y) · log(1 − σ(z)) ]
```

### 8.2 Arsitektur dan jumlah parameter

| Lapisan | Operasi | Bentuk keluaran | Parameter terlatih |
|---|---|---|---|
| Input | window terstandarisasi | 56 kanal × 150 waktu | — |
| Conv1 | Conv1D 56→64, kernel 5, padding 2 | 64 × 150 | 64·56·5 + 64 = **17.984** |
| BN1 + ReLU | BatchNorm (γ, β) lalu max(0, ·) | 64 × 150 | 64 + 64 = **128** |
| Pool1 | MaxPool ukuran 2 | 64 × 75 | — |
| Conv2 | Conv1D 64→128, kernel 3, padding 1 | 128 × 75 | 128·64·3 + 128 = **24.704** |
| BN2 + ReLU | BatchNorm lalu ReLU | 128 × 75 | 128 + 128 = **256** |
| Pool2 | MaxPool ukuran 2 (⌊75/2⌋) | 128 × 37 → 37 langkah × 128 fitur | — |
| GRU | 1 lapis, 64 unit, satu arah | 64 (state terakhir) | 192·128 + 192·64 + 192 + 192 = **37.248** |
| FC1 + ReLU | 64 → 32 | 32 | 32·64 + 32 = **2.080** |
| FC2 | 32 → 1 | 1 (logit) | 32 + 1 = **33** |
| Sigmoid | 1 / (1 + e^(−logit)) | probabilitas 0–1 | — |
| | | **Total** | **82.433** |

BatchNorm juga menyimpan `running_mean` dan `running_var`, yaitu statistik hasil pelatihan, bukan parameter yang dilatih. Dropout 0,3 hanya aktif saat pelatihan.

### 8.3 Perhitungan tiap lapisan

**a. Standarisasi per kanal:**

```
Z[t, c] = (X[t, c] − μ_c) / σ_c
```

**b. Konvolusi 1D:**

```
Conv1:  y[o, t] = bias[o] + Σ_{c=1..56} Σ_{j=0..4} W[o, c, j] · Z[c, t + j − 2]      (di luar tepi = 0)
Conv2:  y[o, t] = bias[o] + Σ_{c=1..64} Σ_{j=0..2} W[o, c, j] · a[c, t + j − 1]
```

Conv1 melihat 5 sampel (50 ms) di 56 subcarrier sekaligus. Conv2 melihat 3 langkah setelah Pool1 (±60 ms).

**c. BatchNorm + ReLU:**

```
BN(y)   = (y − running_mean) / √(running_var + 0,00001) · γ + β
ReLU(v) = max(0, v)
```

**d. MaxPool ukuran 2:** `p[o, t] = max(a[o, 2t], a[o, 2t + 1])`. Panjang waktu 150 → 75 → 37.

**e. GRU** (rumus PyTorch, 37 langkah, `h₀ = 0`):

```
r_t  = σ(W_ir·x_t + b_ir + W_hr·h_{t−1} + b_hr)                 reset gate
z_t  = σ(W_iz·x_t + b_iz + W_hz·h_{t−1} + b_hz)                 update gate
n_t  = tanh(W_in·x_t + b_in + r_t ⊙ (W_hn·h_{t−1} + b_hn))      kandidat state
h_t  = (1 − z_t) ⊙ n_t + z_t ⊙ h_{t−1}
```

`x_t` adalah vektor 128 fitur dari Pool2. `W_i*` berukuran 64 × 128 dan `W_h*` berukuran 64 × 64. CNN mengenali pola lokal, sedangkan GRU merangkum urutan pola itu sepanjang 1,5 detik ke dalam `h₃₇`.

**f. Klasifikasi:**

```
a     = ReLU(W₁ · h₃₇ + b₁)          W₁: 32 × 64
logit = W₂ · a + b₂                  W₂: 1 × 32
p     = 1 / (1 + e^(−logit))         probabilitas jatuh
```

### 8.4 Contoh perhitungan pada data asli

Sesi `office_room/2026-10-26_person_m_continuous_01`. Label jatuh pertama: **116,2–117,2 s**. Dua window ditelusuri lapis demi lapis dengan bobot asli model.

| Besaran | Window JATUH (berakhir 117,49 s) | Window TENANG (berakhir 82,74 s) |
|---|---|---|
| Kualitas | 98,7 paket/s, jeda maks 20 ms → ok | 98,0 paket/s, jeda maks 20 ms → ok |
| Input X: min / maks / std | −29,66 / 61,59 / 16,85 | −26,44 / 30,65 / 12,36 |
| Setelah standarisasi: min / maks / std | −2,83 / **5,94** / 1,42 | −2,32 / 2,86 / 1,04 |
| Conv1 + BN + ReLU: neuron aktif, maks | 49,4%, 9,02 | 54,6%, 6,02 |
| Conv2 + BN + ReLU: neuron aktif, maks | 46,3%, **12,21** | 44,1%, 7,35 |
| GRU: rata-rata update gate z, ‖h₃₇‖ | 0,610 , 6,55 | 0,624 , 7,18 |
| FC1: neuron aktif | 16 / 32 | 14 / 32 |
| **Logit** | **+4,0446** | **−6,9627** |
| **p = 1/(1+e^(−logit))** | 1/(1+e^(−4,0446)) = **0,9828** | 1/(1+e^(6,9627)) = **0,0009** |

Saat jatuh, amplitudo setelah standarisasi melonjak hampir 6 kali simpangan baku data latih, dan aktivasi Conv2 jauh lebih besar dibanding saat tenang (12,21 dibanding 7,35). Pola ini diubah GRU dan FC menjadi logit positif besar. Hasil penelusuran manual sama persis dengan `model.probability()`.

---

## BAGIAN ML — KEPUTUSAN ALARM (Tahap 9)

Untuk setiap window (4 kali per detik), dengan `t` = waktu akhir window:

```
JIKA  quality = ok
 DAN  p ≥ 0,48                                  (threshold)
 DAN  t − t_alarm_terakhir ≥ 4,0 s              (cooldown)
MAKA  ALARM → "JATUH: YA" ,  t_alarm_terakhir = t
SELAIN ITU   → "JATUH: TIDAK"
```

- **Threshold 0,48:** ditentukan dari **data validasi trial**, yaitu 20% trial per sesi yang disisihkan saat pelatihan dan tidak dipakai melatih bobot. Untuk setiap kandidat 0,05–0,95 dihitung
  ```
  J = recall + spesifisitas − 1          (indeks Youden)
  ```
  dan dipilih J terbesar: **J = 0,7751 pada threshold 0,48** (recall validasi 0,927, spesifisitas 0,848). Threshold ini dikunci sebelum dipakai di data continuous. Perhitungannya ada di `ml_model/threshold.py`, dan hasilnya di `ml_model/experiments/all_rooms_revised/seed_42/threshold_validation.json`.
- **Cooldown 4 s:** pengaturan awal. Setelah alarm, alarm berikutnya ditahan 4 detik.

**Contoh** (sesi office `m_01`, jatuh 116,2–117,2 s; nilai dari `pred_arv_seed42.csv`):

| Akhir window (s) | p | Keputusan |
|---|---|---|
| 116,24 | 0,005 | TIDAK (< 0,48) |
| 116,49 | 0,070 | TIDAK |
| **116,74** | **0,550** | **YA → ALARM** |
| 116,99 – 120,49 | 0,014 – 0,983 | TIDAK (cooldown sampai 120,74 s) |
| 120,74 | 0,007 | TIDAK (< 0,48) |
| 120,99 | 0,093 | TIDAK (< 0,48) |
| 121,24 | 0,378 | TIDAK (< 0,48) |

**Latensi** = 116,74 − 116,2 = **0,54 s**.

Tahap pasca-deteksi lain di repo, yaitu Cascaded DSP dan Post-Impact Verifier, **tidak dipakai**.

---

## Tahap 10 — Penilaian per-event (`score_events.py`)

**Label kebenaran:** `events.csv` berisi interval jatuh `[mulai, selesai]` yang ditandai manual dari video.

**Rumus penilaian:**

```
Event terdeteksi  ⇔  ada alarm pada  mulai ≤ t_alarm ≤ selesai + 2 s
Latensi           =  t_alarm_pertama − mulai
False alarm       =  alarm yang tidak berada di jendela jatuh mana pun
Jam non-jatuh     =  (durasi window lolos quality gate − durasi yang tumpang-tindih dengan jatuh) / 3600
Recall (akurasi)  =  terdeteksi / total jatuh
FNR               =  1 − recall
FA per jam        =  false alarm / jam non-jatuh
```

**Hasil** (7 sesi, `event_report_50_new.json`):

| Besaran | Perhitungan | Hasil |
|---|---|---|
| Recall | 45 / 52 | **86,5%** (target ≥85% tercapai) |
| FNR | 7 / 52 | **13,5%** |
| False alarm | 244 alarm / 0,704 jam non-jatuh | ≈ 347 per jam |
| Latensi | 45 deteksi | median 0,69 s, rata-rata 0,90 s, rentang 0,03–3,71 s; 43/45 < 3 s |

Contoh untuk satu sesi, office `m_01`: 10/10 jatuh terdeteksi, 69 false alarm dalam 0,2462 jam non-jatuh (≈ 280 per jam).

**Untuk informasi, bukan dasar pemilihan:** recall pada 7 sesi yang sama untuk threshold lain (cooldown 4 s): 0,30 → 88,5%; 0,40 → 86,5%; 0,45 → 86,5%; **0,48 → 86,5%**; 0,50 → 86,5%; 0,55 → 84,6%; 0,60 → 84,6%; 0,70 → 80,8%. Hasil ≥85% stabil di rentang 0,30–0,50. Pada semua 8 sesi lab N208/office berdata baik: 47/56 = 83,9%.
