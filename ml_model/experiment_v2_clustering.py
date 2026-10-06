import os
import json
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from scipy.spatial.distance import euclidean

# Import dari codebase kita
from model import CNN1D_GRU_FallDetector
from train_v1 import train_model
from augment import AugmentedCSIDataset

def main():
    print("============================================================")
    print("   SISTEM TAHAP 2: SEMI-SUPERVISED CLUSTERING (PSEUDO-LABEL)")
    print("============================================================")
    
    data_path = Path("preprocessing/processed/now_opi_2win_025_200/manual_labels/filtered_windows.npz")
    data = np.load(data_path, allow_pickle=True)
    
    X_all = data["X"]
    y_all = data["y_binary"]
    trials_all = data["trial_id"]
    
    # 2. Seleksi Fitur (12 Channel Terbaik)
    # Sama seperti di Tahap 1 agar apple-to-apple
    X_var = np.var(X_all, axis=1) # (N, 56)
    var_per_channel = np.mean(X_var, axis=0)
    top_12_idx = np.argsort(var_per_channel)[-12:]
    X_selected = X_all[:, :, top_12_idx] # (N, 200, 12)
    
    # 3. Pisahkan Data Terlabel (1 & 0) dan Netral (-1)
    labeled_mask = (y_all != -1)
    neutral_mask = (y_all == -1)
    
    X_labeled = X_selected[labeled_mask]
    y_labeled = y_all[labeled_mask]
    trials_labeled = trials_all[labeled_mask]
    
    X_neutral = X_selected[neutral_mask]
    trials_neutral = trials_all[neutral_mask]
    
    print(f"[INFO] Data Labeled (1 dan 0) : {len(X_labeled)} windows")
    print(f"[INFO] Data Netral (Abu-abu)  : {len(X_neutral)} windows")
    
    # 4. Semi-Supervised Clustering
    # Kita reduksi dimensi dulu menggunakan PCA agar centroid-nya akurat
    X_flat_labeled = X_labeled.reshape(X_labeled.shape[0], -1)
    X_flat_neutral = X_neutral.reshape(X_neutral.shape[0], -1)
    
    pca = PCA(n_components=10)
    X_pca_labeled = pca.fit_transform(X_flat_labeled)
    X_pca_neutral = pca.transform(X_flat_neutral)
    
    # Hitung Titik Pusat (Centroid)
    centroid_fall = np.mean(X_pca_labeled[y_labeled == 1], axis=0)
    centroid_nonfall = np.mean(X_pca_labeled[y_labeled == 0], axis=0)
    
    print("\n[INFO] Menjalankan Clustering untuk melabeli zona abu-abu...")
    y_pseudo = []
    fall_assigned = 0
    nonfall_assigned = 0
    
    for i in range(len(X_pca_neutral)):
        dist_fall = euclidean(X_pca_neutral[i], centroid_fall)
        dist_nonfall = euclidean(X_pca_neutral[i], centroid_nonfall)
        
        if dist_fall < dist_nonfall:
            y_pseudo.append(1)
            fall_assigned += 1
        else:
            y_pseudo.append(0)
            nonfall_assigned += 1
            
    y_pseudo = np.array(y_pseudo)
    print(f"       -> {fall_assigned} window abu-abu masuk ke Geng Jatuh (1)")
    print(f"       -> {nonfall_assigned} window abu-abu masuk ke Geng Bukan Jatuh (0)")
    
    # 5. Gabungkan Kembali Data (Labeled + Pseudo-Labeled)
    X_final = np.concatenate([X_labeled, X_neutral], axis=0)
    y_final = np.concatenate([y_labeled, y_pseudo], axis=0)
    trials_final = np.concatenate([trials_labeled, trials_neutral], axis=0)
    
    # 6. Split Data (Train, Val, Test) tanpa kebocoran (by trial_id)
    unique_trials = np.unique(trials_final)
    train_trials, test_trials = train_test_split(unique_trials, test_size=0.15, random_state=456)
    train_trials, val_trials = train_test_split(train_trials, test_size=0.15, random_state=456)
    
    def get_split(t_list):
        mask = np.isin(trials_final, t_list)
        return X_final[mask], y_final[mask]
        
    X_train, y_train = get_split(train_trials)
    X_val, y_val = get_split(val_trials)
    X_test, y_test = get_split(test_trials)
    
    # 7. Standard Scaling
    mean_val = np.mean(X_train, axis=(0, 1), keepdims=True)
    std_val = np.std(X_train, axis=(0, 1), keepdims=True) + 1e-8
    
    X_train = (X_train - mean_val) / std_val
    X_val = (X_val - mean_val) / std_val
    X_test = (X_test - mean_val) / std_val
    
    # 8. Hitung Bobot Positif
    num_neg = np.sum(y_train == 0)
    num_pos = np.sum(y_train == 1)
    pos_weight = float(num_neg / num_pos) if num_pos > 0 else 1.0
    
    # 9. Buat Direktori Eksperimen dan Simpan Data
    print("\n[INFO] Menyimpan Data Hasil Clustering...")
    exp_dir = Path("experiments/v2_clustering_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    exp_dir.mkdir(parents=True, exist_ok=True)
    
    np.savez(
        exp_dir / "v1_split.npz",
        X_train=X_train, y_train=y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test
    )
    
    # 10. Training Model menggunakan fungsi train_v1
    print("\n[INFO] Memulai Pelatihan Model dengan Data Baru...")
    train_model(experiment_dir=exp_dir)
    
    print("\nSelesai! Eksperimen V2 berhasil dijalankan.")

if __name__ == "__main__":
    main()
