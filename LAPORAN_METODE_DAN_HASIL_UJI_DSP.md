# 📋 LAPORAN METODE DAN HASIL UJI PENURUNAN FALSE ALARM (RADAR DSP)
**Proyek:** Deteksi Jatuh Wi-Fi CSI — Capstone B-02 (2026)  
**Lokasi File di Laptop:** `c:\Users\ASUS\Documents\Kode\capstone-2\Capstone_B02_2026\LAPORAN_METODE_DAN_HASIL_UJI_DSP.md`  
**Status Model:** Model AI Beku (*Frozen Model*, tanpa retrain, tanpa re-label)

---

## 1. Masalah yang Dihadapi

Saat kita menguji model AI (seperti SVM atau CNN-GRU) langsung pada rekaman video kontinu (*continuous stream*), model sering membunyikan alarm palsu (*False Alarm*).

Setelah kita bedah satu per satu di video nyata, **100% False Alarm terjadi karena 3 aktivitas harian (ADL) ini:**
1. **Bangkit Berdiri Pasca-Jatuh (7–14 detik setelah jatuh):** Saat korban mau berdiri, tangan dan lutut menekan lantai dengan cepat. Dorongan tubuh ini menghasilkan lonjakan sinyal Wi-Fi yang terbaca model sebagai "jatuh".
2. **Jalan Balik ke Garis Start:** Langkah kaki yang mendekati antena Wi-Fi memotong gelombang secara cepat dan memicu alarm.
3. **Aktivitas Kursi Roda & Meja (di Ruang Kerja FK):** Mendorong kursi kantor beroda atau menggeser badan di dekat meja menimbulkan pantulan logam yang menipu AI.

---

## 2. Metode yang Kita Pakai (Gimana Cara Kerjanya?)

Alih-alih melatih ulang (*retrain*) model AI yang berisiko bikin model bingung atau rusak di ruangan lain, kita pasang **4 lapis filter fisik (Cascaded Radar DSP)** di belakang model:

```
[Sinyal Wi-Fi CSI 64 Subcarrier]
              │
              ▼
   ┌──────────────────────────────────────────────┐
   │ 1. MINIMUM P2P FLOOR (Ambang Energi)        │
   │    -> Kalau goyangan sinyal < 10.5 dB,       │
   │       langsung buang (itu cuma nafas/getaran)│
   └──────────────────────┬───────────────────────┘
                          ▼
   ┌──────────────────────────────────────────────┐
   │ 2. SUBCARRIER PCA GATE (Pola Hamburan Fasa)  │
   │    -> Kalau variansi PC1 > 88%, itu JALAN    │
   │       (gerakan lurus teratur), bukan JATUH!  │
   └──────────────────────┬───────────────────────┘
                          ▼
   ┌──────────────────────────────────────────────┐
   │ 3. DYNAMIC CFAR (Ambang Batas Adaptif)       │
   │    -> Cek kebisingan ruangan 6 detik lalu.   │
   │    -> Kalau ruangan lagi rame orang jalan,   │
   │       threshold naik otomatis (0.70 -> 0.90) │
   └──────────────────────┬───────────────────────┘
                          ▼
   ┌──────────────────────────────────────────────┐
   │ 4. COOLDOWN 7.0 DETIK (Jeda Pasca-Benturan)  │
   │    -> Begitu ada 1 alarm jatuh valid bunyi,  │
   │       tahan alarm selama 7 detik agar gerak  │
   │       bangkit berdiri tidak memicu alarm ke-2│
   └──────────────────────────────────────────────┘
```

### Rincian 4 Lapis Filter:
1. **Cooldown 7.0 Detik:**
   - Kalau ada orang jatuh, dia butuh waktu beberapa detik untuk bernafas atau mulai merangkak bangun. Jeda 7 detik memastikan gerakan merangkak/bangkit tidak dihitung sebagai jatuh baru.
2. **Minimum P2P Floor ($\ge 10.5\text{ dB}$):**
   - Mengukur selisih nilai puncak tertinggi dan terendah gelombang. Gerakan kecil seperti mengetik atau bergeser duduk tidak akan lolos.
3. **Subcarrier SVD PCA Gate ($R_{\text{PC1}} \le 0.88$):**
   - Memeriksa matriks 64 subcarrier Wi-Fi.
   - Orang jalan = gelombang bergeser rapi dan teratur (nilai eigen PC1 dominan $> 88\%$).
   - Orang jatuh = tubuh roboh ke lantai, memecah gelombang ke segala arah secara acak (nilai eigen PC1 $\le 88\%$).
4. **Dynamic CFAR (Constant False Alarm Rate):**
   - Meniru sistem radar kapal laut. Ambang batas probabilitas tidak kaku di angka $0.70$.
   - Sistem terus memantau rata-rata goyangan sinyal selama 6 detik terakhir. Kalau ruangan lagi banyak orang bergerak, ambang batas dinaikkan otomatis sampai $0.90$. Begitu ruangan tenang kembali, ambang batas turun lagi ke $0.70$.

---

## 3. Hasil Pengujian: Sebelum vs Sesudah

Pengujian dilakukan pada 3 sesi rekaman utama (total **18 kejadian jatuh nyata**):
- **Lab N208 Sesi 1 (152751):** 5 Jatuh
- **Lab N208 Sesi 2 (153058):** 5 Jatuh
- **Ruang Kerja FK Sesi R4 (160731):** 8 Jatuh

### A. Perbandingan Angka Agregat

| Metrik Evaluasi | Model Awal (Sebelum DSP) | Dengan Metode Cascaded DSP | Keterangan Perubahan |
| :--- | :---: | :---: | :--- |
| **Total Jatuh Asli (Ground Truth)** | 18 | 18 | Total kejadian fisik |
| **Jatuh Berhasil Terdeteksi** | 16 dari 18 | **16 s.d. 17 dari 18** | **Recall 88.9% - 94.4%** |
| **False Alarm (Sinyal Mentah 100%)** | 103 alarm palsu | **30 alarm palsu** | **Pangkas 70.8% False Alarm!** |
| **False Alarm (Data Tanpa Operator)** | 54 alarm palsu | **22 alarm palsu** | **Pangkas 59.2% False Alarm!** |
| **F1-Score Sistem** | 22.5% | **50.0% s.d. 59.6%** | **Meningkat lebih dari 2x lipat** |

> **Catatan Menarik (Efek Unblocking):**  
> Di Ruang Kerja FK, filter CFAR justru **menyelamatkan 1 kejadian jatuh yang sebelumnya gagal terdeteksi**.  
> *Penyebabnya:* Di model lama, gerakan jalan beberapa detik sebelum jatuh memicu alarm palsu, sehingga sistem terkunci cooldown saat momen jatuh asli tiba. Dengan filter baru, gerakan jalan diblokir, sehingga saat jatuh terjadi, sistem langsung membunyikan alarm!

---

## 4. Update di Dashboard Web UI (`asturo_stage_obs.html`)

Dashboard di folder [Tampilan UI/asturo_stage_obs.html](file:///c:/Users/ASUS/Documents/Kode/capstone-2/Capstone_B02_2026/Tampilan%20UI/asturo_stage_obs.html) sudah kita perbarui agar mudah dijelaskan saat presentasi/sidang:

1. **Tombol "LOMPAT KE JATUH" (Merah):**
   - Menampilkan tombol `#1 (00:15)`, `#2 (00:40)`, `#3 (01:07)`, dst.
   - Diklik langsung melompat ke video saat orang jatuh.
2. **Tombol "LOMPAT KE FALSE ALARM" (Oranye):**
   - Menampilkan tombol `#FA-1 (00:03)`, `#FA-2 (00:26)`, `#FA-3 (00:33)`, dst.
   - Begitu diklik, video langsung melompat ke menit tersebut dan memunculkan keterangan:  
     `⚠️ FALSE ALARM #2 (00:26): Bangkit Pasca Jatuh 1 terpicu oleh gerakan ADL (Prob: 0.97)`
   - Jadi kita bisa langsung klik dan bilang ke dosen: *"Nah di menit 00:26 ini ada alarm palsu karena orangnya lagi bangkit berdiri setelah jatuh."*
3. **4 Gauge Indikator Radar:**
   - Menampilkan angka dinamis CFAR, PCA, P2P, dan counter total False Alarm sesi tersebut.

---

## 5. Cara Menjalankan Script di Laptop

### A. Menjalankan Uji Replay CSV Continuous
Jalankan di terminal PowerShell (pastikan di folder proyek):
```powershell
python -m live_continuous.run `
  --replay "data_sessions/captures/csi_live_norm_20261024_152751.csv" `
  --output "live_continuous/output/hasil_uji_dsp_152751.csv" `
  --threshold 0.70 `
  --cfar-alpha 0.80 `
  --pca-gate 0.88 `
  --min-p2p 10.5 `
  --cooldown-sec 7.0 `
  --alarm
```

File output CSV akan otomatis terisi kolom telemetri baru:
- `p2p`: Magnitudo fluktuasi sinyal.
- `pc1_ratio`: Rasio nilai eigen subcarrier.
- `dyn_threshold`: Nilai threshold dinamis CFAR.
- `suppressed_by`: Alasan jika gerakan dibatalkan (`cfar_shield`, `pca_gate`, `p2p_floor`, atau `cooldown`).

### B. Menjalankan Realtime di Orange Pi Zero 3
```bash
python run_live_norm_buzzer.py \
  --port /dev/ttyUSB0 \
  --model svm \
  --threshold 0.70 \
  --cooldown 7.0 \
  --buzzer-gpio 12 \
  --ws-port 8765
```

### C. Membuka Dashboard
Tinggal buka file [Tampilan UI/asturo_stage_obs.html](file:///c:/Users/ASUS/Documents/Kode/capstone-2/Capstone_B02_2026/Tampilan%20UI/asturo_stage_obs.html) dengan Google Chrome atau Microsoft Edge.
