import csv
from pathlib import Path
import numpy as np

# Konfigurasi subcarrier sesuai parser kelompokmu
N_SC = 64
SKIP_IDX = set(range(0, 4)) | {32} | set(range(61, 64))
VALID_IDX = [i for i in range(N_SC) if i not in SKIP_IDX]
N_VALID = len(VALID_IDX)

def parse_txt_to_csv(input_txt_path, output_csv_path):
    print(f"[INFO] Memproses file log: {input_txt_path}")
    sc_cols = [f"sc_{i:03d}" for i in range(N_VALID)]
    header = ["seq", "timestamp_us", "rssi"] + sc_cols
    
    rows_written = 0
    with open(input_txt_path, 'r', encoding='utf-8', errors='ignore') as f_in, \
         open(output_csv_path, 'w', newline='', encoding='utf-8') as f_out:
        
        writer = csv.writer(f_out)
        writer.writerow(header)
        
        for line in f_in:
            if 'CSI_DATA' not in line:
                continue
            try:
                b0 = line.index('[')
                b1 = line.rindex(']')
                csi_raw = line[b0:b1 + 1]
                parts = line[:b0].rstrip(',"').split(',')
                
                if len(parts) < 14:
                    continue
                
                vals = [int(x) for x in csi_raw.strip('[]').split(',')
                        if x.strip().lstrip('-').isdigit()]
                if len(vals) < N_SC * 2:
                    continue
                
                im = np.array(vals[0::2], dtype=float)
                re = np.array(vals[1::2], dtype=float)
                amp = np.sqrt(im**2 + re**2)[VALID_IDX]
                
                seq = int(parts[1]) if parts[1].lstrip('-').isdigit() else 0
                ts_us = int(parts[9]) if parts[9].lstrip('-').isdigit() else 0
                rssi = int(parts[3]) if parts[3].lstrip('-').isdigit() else -70
                
                row = [seq, ts_us, rssi] + [f"{a:.4f}" for a in amp]
                writer.writerow(row)
                rows_written += 1
            except Exception:
                continue
                
    print(f"[SUKSES] Berhasil mengekstrak {rows_written} baris data ke: {output_csv_path}")

if __name__ == "__main__":
    # Contoh penggunaan mengubah file sample .txt menjadi struktur folder dataset uji
    txt_source = Path("../csi_extraction/tests/sample_raw_esp_log.txt")
    
    # Simpan ke folder struktur dataset (misalnya kategori 'walk')
    target_dir = Path("./datasets/walk")
    target_dir.mkdir(parents=True, exist_ok=True)
    
    output_csv = target_dir / "trial_sample_01.csv"
    parse_txt_to_csv(txt_source, output_csv)