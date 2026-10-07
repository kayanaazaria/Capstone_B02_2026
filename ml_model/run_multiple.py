import subprocess
import sys
import argparse

from config import MODEL_NAME
from models import MODEL_NAMES

def run_multiple_experiments(num_runs=25, use_augment=False, model_name=MODEL_NAME, epochs=None):
    print(f"============================================================")
    print(f"       MEMULAI {num_runs} KALI EKSPERIMEN OTOMATIS")
    print(f"       [MODEL] {model_name}")
    if use_augment:
        print(f"       [MODE] Augmentasi Data: AKTIF (--augment)")
    else:
        print(f"       [MODE] Augmentasi Data: NONAKTIF")
    print(f"============================================================")

    for i in range(1, num_runs + 1):
        print(f"\n[INFO] Menjalankan Eksperimen ke-{i} dari {num_runs}...")

        # Menyiapkan perintah dasar untuk menjalankan run_experiment.py
        cmd = [sys.executable, "run_experiment.py", "--model", model_name]

        if epochs is not None:
            cmd += ["--epochs", str(epochs)]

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
    print(f"   SELESAI! Jalankan 'python evaluate_stability.py --model {model_name}' untuk melihat rekap.")
    print(f"============================================================")

if __name__ == "__main__":
    # Setup argumen parser untuk mendeteksi flag --augment dari terminal
    parser = argparse.ArgumentParser(description="Jalankan beberapa eksperimen otomatis.")
    parser.add_argument(
        "--augment", 
        action="store_true", 
        help="Aktifkan flag ini jika ingin menggunakan augmentasi data pada eksperimen."
    )
    parser.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default=MODEL_NAME,
        help=f"Model architecture (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=25,
        help="Jumlah run (default: 25)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override TRAINING_CONFIG['epochs']",
    )
    args = parser.parse_args()

    run_multiple_experiments(
        num_runs=args.runs,
        use_augment=args.augment,
        model_name=args.model,
        epochs=args.epochs,
    )
