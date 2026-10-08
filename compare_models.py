import sys
import torch
import joblib
import numpy as np
from pathlib import Path

# Tambahkan path agar bisa import dari folder ml_model dan preprocessing
sys.path.append(str(Path(__file__).resolve().parent))
sys.path.append(str(Path(__file__).resolve().parent / "ml_model"))

from ml_model.model import CNN1D_GRU_FallDetector
from preprocessing.pipeline.preprocess_pipeline_v1 import process_trial

# ==========================================
# 1. NUMPY MODEL CLASS (Dari realtime_detector)
# ==========================================
def relu(x): return np.maximum(0, x)
def sigmoid(x): x = np.clip(x, -500, 500); return 1.0 / (1.0 + np.exp(-x))
def tanh(x): return np.tanh(x)

def conv1d(x, w, b, padding=0, stride=1):
    batch, in_c, in_len = x.shape
    out_c, _, k = w.shape
    padded = np.pad(x, ((0,0), (0,0), (padding, padding)), mode='constant')
    out_len = (in_len + 2*padding - k) // stride + 1
    out = np.zeros((batch, out_c, out_len), dtype=np.float32)
    for i in range(out_len):
        start = i * stride
        patch = padded[:, :, start:start+k]
        out[:, :, i] = np.tensordot(patch, w, axes=([1, 2], [1, 2])) + b
    return out

def maxpool1d(x, k, stride=None):
    if stride is None: stride = k
    batch, channels, in_len = x.shape
    out_len = (in_len - k) // stride + 1
    out = np.zeros((batch, channels, out_len), dtype=np.float32)
    for i in range(out_len):
        start = i * stride
        out[:, :, i] = np.max(x[:, :, start:start+k], axis=2)
    return out

def batchnorm1d(x, rm, rv, w, b, eps=1e-5):
    rm = rm.reshape(1, -1, 1); rv = rv.reshape(1, -1, 1)
    w = w.reshape(1, -1, 1); b = b.reshape(1, -1, 1)
    return w * (x - rm) / np.sqrt(rv + eps) + b

def gru_layer(x, w_ih, w_hh, b_ih, b_hh):
    batch, seq, in_size = x.shape
    hidden_size = w_hh.shape[1]
    h_t = np.zeros((batch, hidden_size), dtype=np.float32)
    out = np.zeros((batch, seq, hidden_size), dtype=np.float32)
    for t in range(seq):
        x_t = x[:, t, :]
        gates_i = np.dot(x_t, w_ih.T) + b_ih
        gates_h = np.dot(h_t, w_hh.T) + b_hh
        r_i, z_i, n_i = np.split(gates_i, 3, axis=-1)
        r_h, z_h, n_h = np.split(gates_h, 3, axis=-1)
        r = sigmoid(r_i + r_h); z = sigmoid(z_i + z_h); n = tanh(n_i + r * n_h)
        h_t = (1 - z) * n + z * h_t
        out[:, t, :] = h_t
    return out

class NumpyFallDetector:
    def __init__(self, npz_path):
        self.w = np.load(npz_path)
    def forward(self, x):
        x = x.transpose(0, 2, 1)
        x = conv1d(x, self.w['conv_block.0.weight'], self.w['conv_block.0.bias'], padding=2)
        x = batchnorm1d(x, self.w['conv_block.1.running_mean'], self.w['conv_block.1.running_var'], self.w['conv_block.1.weight'], self.w['conv_block.1.bias'])
        x = relu(x)
        x = maxpool1d(x, 2)
        x = conv1d(x, self.w['conv_block.5.weight'], self.w['conv_block.5.bias'], padding=1)
        x = batchnorm1d(x, self.w['conv_block.6.running_mean'], self.w['conv_block.6.running_var'], self.w['conv_block.6.weight'], self.w['conv_block.6.bias'])
        x = relu(x)
        x = maxpool1d(x, 2)
        x = x.transpose(0, 2, 1)
        out_f = gru_layer(x, self.w['gru.weight_ih_l0'], self.w['gru.weight_hh_l0'], self.w['gru.bias_ih_l0'], self.w['gru.bias_hh_l0'])
        out_b = gru_layer(x[:, ::-1, :], self.w['gru.weight_ih_l0_reverse'], self.w['gru.weight_hh_l0_reverse'], self.w['gru.bias_ih_l0_reverse'], self.w['gru.bias_hh_l0_reverse'])
        x = np.concatenate([out_f, out_b[:, ::-1, :]], axis=-1)
        out_f = gru_layer(x, self.w['gru.weight_ih_l1'], self.w['gru.weight_hh_l1'], self.w['gru.bias_ih_l1'], self.w['gru.bias_hh_l1'])
        out_b = gru_layer(x[:, ::-1, :], self.w['gru.weight_ih_l1_reverse'], self.w['gru.weight_hh_l1_reverse'], self.w['gru.bias_ih_l1_reverse'], self.w['gru.bias_hh_l1_reverse'])
        x = np.concatenate([out_f, out_b[:, ::-1, :]], axis=-1)
        x = x[:, -1, :]
        x = np.dot(x, self.w['fc.0.weight'].T) + self.w['fc.0.bias']
        x = relu(x)
        x = np.dot(x, self.w['fc.3.weight'].T) + self.w['fc.3.bias']
        return x


# ==========================================
# 2. FUNGSI PEMBANDING
# ==========================================
def main():
    if len(sys.argv) < 2:
        print("Penggunaan: python compare_models.py <path_ke_file_csv_rekaman>")
        sys.exit(1)
        
    csv_path = Path(sys.argv[1])
    if not csv_path.exists():
        print(f"File tidak ditemukan: {csv_path}")
        sys.exit(1)

    exp_dir = Path("ml_model/experiments")
    dirs = [d for d in exp_dir.iterdir() if d.is_dir() and "v1_baseline" in d.name]
    latest_dir = max(dirs, key=lambda d: d.stat().st_mtime)

    print("\n[1] Memuat PyTorch Model (.pt)...")
    from ml_model.config import MODEL_CONFIG
    pt_model = CNN1D_GRU_FallDetector(model_config=MODEL_CONFIG)
    pt_model.load_state_dict(torch.load(latest_dir / "best_model.pt", map_location='cpu'))
    pt_model.eval()

    print("[2] Memuat Numpy Model (.npz)...")
    np_model = NumpyFallDetector(Path("model_weights_c.npz"))

    print(f"\n[3] Preprocessing file rekaman: {csv_path.name}")
    # Gunakan pipeline V1 persis seperti saat training
    windows = process_trial(csv_path, "test_activity", verbose=False)
    
    if not windows:
        print("Gagal mengekstrak window (durasi terlalu pendek atau kualitas buruk).")
        sys.exit(1)
        
    print(f"    Berhasil mengekstrak {len(windows)} window (masing-masing 2 detik).")

    # Ambil channel terpilih dan Scaler dari folder eksperimen terbaru
    sel_channels = np.load(latest_dir / "selected_channels.npy")
    scaler = joblib.load(latest_dir / "v1_scaler.joblib")

    print("\n[4] MEMULAI UJI TARUNG (PyTorch vs Numpy)\n")
    print("-" * 65)
    print(f"{'Window':<8} | {'PyTorch (.pt)':<15} | {'Numpy (.npz)':<15} | {'Selisih (Diff)':<15}")
    print("-" * 65)

    for i, w in enumerate(windows):
        # Filter channel
        w_selected = w[:, sel_channels]
        
        # Scaling
        T, C = w_selected.shape
        w_scaled = scaler.transform(w_selected).reshape(1, T, C)
        
        # 1. Inferensi PyTorch
        w_tensor = torch.tensor(w_scaled, dtype=torch.float32)
        with torch.no_grad():
            pt_logits = pt_model(w_tensor)
            pt_prob = torch.sigmoid(pt_logits).item()
            
        # 2. Inferensi Numpy
        np_logits = np_model.forward(w_scaled.astype(np.float32))
        np_prob = float(sigmoid(np_logits[0][0]))
        
        diff = abs(pt_prob - np_prob)
        print(f"Win #{i+1:<3} | {pt_prob*100:6.3f}%        | {np_prob*100:6.3f}%        | {diff:.7f}")
        
    print("-" * 65)
    print("\n[KESIMPULAN]")
    print("Jika nilai selisih (Diff) di bawah 0.0001, maka kedua model terbukti 100% IDENTIK secara matematis!")

if __name__ == "__main__":
    main()
