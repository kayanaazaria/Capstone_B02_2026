import multiprocessing
import time
import collections
import argparse
import serial
from csi_logger_headless import parse_line

# Konstanta Real-time
WINDOW_SEC = 4.0
STRIDE_SEC = 2.0
SAMPLE_RATE = 100
MAX_SAMPLES = int(WINDOW_SEC * SAMPLE_RATE)

def inference_worker(data_queue):
    print("[AI-CORE] Mesin Real-Time Inference (Core 2) Berjalan!")
    # Ember penyimpan 4 detik terakhir
    window_buffer = collections.deque(maxlen=MAX_SAMPLES)
    
    print(f"[AI-CORE] Menunggu pengumpulan data awal ({WINDOW_SEC} detik)...")
    last_process_time = time.time()
    
    while True:
        # Sedot semua data baru dari pipa RAM
        while not data_queue.empty():
            try:
                frame = data_queue.get_nowait()
                window_buffer.append(frame)
            except Exception:
                break
                
        now = time.time()
        # Jika sudah waktunya memproses (setiap 2 detik) dan ember cukup penuh
        if now - last_process_time >= STRIDE_SEC:
            last_process_time = now
            
            if len(window_buffer) > (MAX_SAMPLES * 0.8): # Minimal 80% penuh
                # 1. Ambil Copy dari Ember (berisi 4 detik data)
                data_snapshot = list(window_buffer)
                
                print(f"\n[AI-CORE] 🕒 Waktunya Memproses! Mengambil {len(data_snapshot)} baris data terakhir.")
                
                # --- TAHAP PREPROCESSING & AI (DARI TEMAN ANDA) ---
                # Di sinilah kode teman Anda (dari preprocess_pipeline_v1) dipanggil!
                
                # 2. Interpolasi (merapikan data menjadi persis 400 baris)
                # signal = interpolate(data_snapshot)
                
                # 3. DC Removal & Butterworth (membuang noise)
                # signal = remove_dc_and_filter(signal)
                
                # 4. Load PCA & Scaler (memeras data menggunakan file .npz)
                # pca_signal = pca.transform(signal)
                
                # 5. Prediksi Model AI (memanggil model.pkl)
                # hasil = model.predict(pca_signal)
                
                # 6. Bunyikan Alarm!
                # if hasil == "JATUH":
                #     print("🚨🚨🚨 BAHAYA! TERDETEKSI JATUH! 🚨🚨🚨")
                # else:
                #     print("🚶 Aman (Berjalan/Diam).")
                
                print("[AI-CORE] (Tempat teman Anda memasukkan fungsi model AI-nya di sini)\n")
            else:
                print(f"[AI-CORE] Menunggu data... baru terkumpul {len(window_buffer)} baris.")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', required=True, help='Serial port')
    p.add_argument('--baud', default=921600, type=int)
    args = p.parse_args()

    # Membuat Pipa Memori (RAM) antar-Core
    realtime_q = multiprocessing.Queue()
    
    # Membangunkan Core 2 untuk Mesin AI
    ai_process = multiprocessing.Process(target=inference_worker, args=(realtime_q,))
    ai_process.start()

    # Core 1: Buka USB dan baca secepat mungkin
    ser = serial.Serial(args.port, args.baud, timeout=0.1)
    ser.dtr = False
    ser.rts = False
    
    print("[MAIN] Membaca USB di Core 1 dan melemparnya ke Core 2...")
    try:
        while True:
            # (Versi disederhanakan: Di produksi nyata, gunakan chunk_reader seperti logger)
            line = ser.readline()
            if b'CSI_DATA' in line:
                parsed = parse_line(line.decode('utf-8', errors='ignore'))
                if parsed:
                    # Lempar data mentah ke Pipa AI
                    realtime_q.put(parsed)
    except KeyboardInterrupt:
        print("\nMematikan sistem...")
    finally:
        ai_process.terminate()
        ser.close()

if __name__ == '__main__':
    main()
