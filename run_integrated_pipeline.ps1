$ErrorActionPreference = "Stop"
$PYTHON = "C:\Users\ASUS\miniconda3\python.exe"

echo "=== 1. PREPROCESSING (Window = 2s) ==="
& $PYTHON preprocessing/pipeline/preprocess_pipeline_v1.py --data preprocessing/datasets_baru --out preprocessing/processed/now_opi_2win_025_200

echo "=== 2. APPLYING OVERLAP RELABELING (0.5s threshold) ==="
& $PYTHON preprocessing/pipeline/apply_fall_annotations.py --input preprocessing/processed/now_opi_2win_025_200/shared_filtered/filtered_windows.npz --data-root preprocessing/datasets_baru --annotations preprocessing/annotations/fall_intervals.csv --output preprocessing/processed/now_opi_2win_025_200/manual_labels/filtered_windows.npz --window-sec 2.0 --stride-sec 0.25 --min-fall-overlap-sec 0.5

echo "=== 3. TRAINING MODEL ==="
& $PYTHON ml_model/run_seeds.py

echo "=== DONE ==="
