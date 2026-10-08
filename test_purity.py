import torch
import numpy as np
import sys
from pathlib import Path

sys.path.append("ml_model")
from model import CNN1D_GRU_FallDetector
from numpy_inference import NumpyFallDetector

np.random.seed(42)
torch.manual_seed(42)

exp_dir = Path("ml_model/experiments")
dirs = [d for d in exp_dir.iterdir() if d.is_dir() and "v1_baseline" in d.name]
latest_dir = max(dirs, key=lambda d: d.stat().st_mtime)
model_path = latest_dir / "best_model.pt"

# PyTorch
model = CNN1D_GRU_FallDetector()
model.load_state_dict(torch.load(model_path, map_location='cpu'))
model.eval()

# Numpy
np_model = NumpyFallDetector(latest_dir / "model_weights_c.npz")

dummy = np.random.randn(1, 150, 12).astype(np.float32)

with torch.no_grad():
    pt_out = model(torch.tensor(dummy)).numpy()

np_out = np_model.forward(dummy)

print("PT Out:", pt_out)
print("NP Out:", np_out)
print("Diff:", np.abs(pt_out - np_out).max())
