import numpy as np
from pathlib import Path

# Buat direktori tujuan shared_filtered
out_dir = Path("./processed/v1/shared_filtered")
out_dir.mkdir(parents=True, exist_ok=True)

# Sesuai kontrak: N=50 windows, 150 timestep, 56 subcarrier
N, T, C = 50, 150, 56
np.random.seed(42)

X = np.random.rand(N, T, C).astype(np.float32)
y = np.array(["walk" if i % 2 == 0 else "fall" for i in range(N)])
trial_id = np.repeat(np.arange(5), 10)  # 5 trial berbeda

np.savez(out_dir / "filtered_windows.npz", X=X, y=y, trial_id=trial_id)
print(f"[SUKSES] Checkpoint dummy tersimpan di: {out_dir / 'filtered_windows.npz'}")