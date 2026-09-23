import subprocess
import sys
import argparse

def run_multiple_experiments(num_runs=5, use_augment=False):
    print(f"============================================================")
    print(f"       MEMULAI {num_runs} KALI EKSPERIMEN OTOMATIS")
    if use_augment:
        print(f"       [MODE] Augmentasi Data: AKTIF (--augment)")
    else:
        print(f"       [MODE] Augmentasi Data: NONAKTIF")
    print(f"============================================================")

    for i in range(1, num_runs + 1):
        print(f"\n[INFO] Menjalankan Eksperimen ke-{i} dari {num_runs}...")

        # Menyiapkan perintah dasar untuk menjalankan run_experiment.py
        cmd = [sys.executable, "run_experiment.py"]
        
        # Jika flag --augment dipanggil, teruskan argumennya ke run_experiment.py
        if use_augment:
            cmd.append("--augment")

        # Menjalankan skrip eksperimen
        result = subprocess.run(cmd)

        if result.returncode != 0:
            print(f"[PERINGATAN] Eksperimen ke-{i} mengalami error/gagal.")
        else:
            print(f"[SUCCESS] Eksperimen ke-{i} selesai.")

    print(f"\n============================================================")
    print(f"   SELESAI! Jalankan 'python evaluate_stability.py' untuk melihat rekap.")
    print(f"============================================================")

if __name__ == "__main__":
    # Setup argumen parser untuk mendeteksi flag --augment dari terminal
    parser = argparse.ArgumentParser(description="Jalankan beberapa eksperimen otomatis.")
    parser.add_argument(
        "--augment", 
        action="store_true", 
        help="Aktifkan flag ini jika ingin menggunakan augmentasi data pada eksperimen."
    )
    args = parser.parse_args()

    # Ubah angka 25 di bawah ini jika ingin jumlah run yang berbeda
    run_multiple_experiments(num_runs=25, use_augment=args.augment)