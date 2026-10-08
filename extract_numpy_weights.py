import torch
import numpy as np
from pathlib import Path
import sys

sys.path.append("ml_model")
from model import CNN1D_GRU_FallDetector

def extract_weights():
    exp_dir = Path("ml_model/experiments")
    dirs = [d for d in exp_dir.iterdir() if d.is_dir() and "v1_baseline" in d.name]
    latest_dir = max(dirs, key=lambda d: d.stat().st_mtime)
    
    model_path = latest_dir / "best_model.pt"
    print(f"Loading {model_path}")
    
    model = CNN1D_GRU_FallDetector()
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    
    weights = {}
    for name, param in model.named_parameters():
        weights[name] = param.detach().numpy()
        
    for name, buffer in model.named_buffers():
        weights[name] = buffer.detach().numpy()
        
    out_path = latest_dir / "model_weights.npz"
    np.savez(out_path, **weights)
    print(f"Saved weights to {out_path}")

if __name__ == "__main__":
    extract_weights()
