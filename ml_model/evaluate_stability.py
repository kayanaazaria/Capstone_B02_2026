import json
from pathlib import Path
import numpy as np

EXPERIMENTS_DIR = Path(__file__).resolve().parent / "experiments"

def check_model_stability():
    recalls = []
    non_fall_recalls = []
    fnrs = []
    accuracies = []
    
    experiment_folders = sorted(EXPERIMENTS_DIR.glob("v1_baseline_*"))
    
    print(f"{'EXPERIMENT NAME':<30} | {'ACCURACY':<10} | {'FALL REC':<10} | {'NON-FALL REC':<12} | {'FNR':<8} | {'FN':<4} | {'FP':<4}")
    print("-" * 95)
    
    for exp_dir in experiment_folders:
        eval_file = exp_dir / "evaluation.json"
        if not eval_file.exists():
            continue
            
        with open(eval_file, "r") as f:
            data = json.load(f)
            
        acc = data["metrics"]["accuracy"]
        fall_recall = data["metrics"]["fall_recall"]
        
        # Ambil nilai dari confusion matrix untuk hitung Non-Fall Recall (Specificity)
        tn = data["confusion_matrix"]["true_negative"]
        fp = data["confusion_matrix"]["false_positive"]
        fn = data["confusion_matrix"]["false_negative"]
        tp = data["confusion_matrix"]["true_positive"]
        
        # Non-Fall Recall = TN / (TN + FP)
        non_fall_recall = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        
        # Hitung FNR (False Negative Rate)
        fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
        
        recalls.append(fall_recall)
        non_fall_recalls.append(non_fall_recall)
        fnrs.append(fnr)
        accuracies.append(acc)
        
        print(f"{exp_dir.name:<30} | {acc*100:6.2f}%    | {fall_recall*100:8.2f}%   | {non_fall_recall*100:10.2f}%    | {fnr*100:6.2f}% | {fn:<4} | {fp:<4}")

    print("-" * 95)
    print(f"RATA-RATA ACCURACY      : {np.mean(accuracies)*100:.2f}% (Std: {np.std(accuracies)*100:.2f}%)")
    print(f"RATA-RATA FALL RECALL   : {np.mean(recalls)*100:.2f}% (Min: {np.min(recalls)*100:.2f}%)")
    print(f"RATA-RATA NON-FALL REC  : {np.mean(non_fall_recalls)*100:.2f}% (Min: {np.min(non_fall_recalls)*100:.2f}%)")
    print(f"RATA-RATA FNR           : {np.mean(fnrs)*100:.2f}% (Max: {np.max(fnrs)*100:.2f}%)")

    # Verifikasi Kriteria Keberhasilan Capstone
    print("\n--- STATUS KRITERIA KESELAMATAN ---")
    if np.min(recalls) >= 0.70:
        print("[LULUS] Terburuk pun Fall Recall tetap di atas 70%!")
    else:
        print("[PERINGATAN] Ada run dengan Fall Recall di bawah 70%.")

    if np.max(fnrs) <= 0.15:
        print("[LULUS] Terburuk pun FNR tetap di bawah 15%!")
    else:
        print("[PERINGATAN] Ada run dengan FNR melampaui 15%.")

if __name__ == "__main__":
    check_model_stability()