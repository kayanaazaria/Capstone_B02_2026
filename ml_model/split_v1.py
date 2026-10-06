from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    DATA_PATH,
    RANDOM_SEED,
    SPLIT_CONFIG,
    MODEL_CONFIG,
    PREPROCESSING_CONFIG,
)


def to_binary(activity_labels):
    """
    Convert activity labels to binary:
    fall_* -> 1
    everything else -> 0
    """
    activity_labels = np.asarray(activity_labels)

    return np.array(
        [
            1 if str(activity).startswith("fall_") else 0
            for activity in activity_labels
        ],
        dtype=np.int64,
    )


def load_v1_data(data_path: Path):
    print(f"[INFO] Loading v1 filtered data from: {data_path}")

    if not data_path.exists():
        raise FileNotFoundError(f"File not found: {data_path}")

    data = np.load(data_path, allow_pickle=True)

    X = data["X"]
    activity_labels = data["y"]
    trial_ids = data["trial_id"]

    target_samples = PREPROCESSING_CONFIG["target_samples"]

    if X.ndim != 3:
        raise ValueError(
            f"Expected 3D input (N, {target_samples}, 56), got {X.shape}"
        )

    if X.shape[1] != target_samples:
        raise ValueError(
            f"Expected {target_samples} timesteps, got {X.shape[1]}"
        )

    if X.shape[2] != 56:
        raise ValueError(
            f"Expected 56 CSI channels, got {X.shape[2]}"
        )

    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("V1 data contains NaN or Inf values.")

    if (
        len(X) != len(activity_labels)
        or len(X) != len(trial_ids)
    ):
        raise ValueError(
            "X, y, and trial_id must have the same number of windows."
        )

    y_binary = to_binary(activity_labels)

    print(f"[INFO] Loaded {len(X)} windows")
    print(f"[INFO] Window shape: {X.shape}")
    print(f"[INFO] Unique trials: {len(np.unique(trial_ids))}")

    print("\n--- V1 PREPROCESSING OUTPUT CHECK ---")
    print(f"X shape              : {X.shape}")
    print(f"Number of windows    : {len(X)}")
    print(f"Number of trials     : {len(np.unique(trial_ids))}")
    print(f"Number of channels   : {X.shape[2]}")
    print(f"Number of timesteps  : {X.shape[1]}")
    print(f"Contains NaN         : {np.isnan(X).any()}")
    print(f"Contains Inf         : {np.isinf(X).any()}")
    print("[SUCCESS] V1 preprocessing output is compatible with CNN-GRU.")

    return X.astype(np.float64), y_binary, trial_ids


def prepare_and_split_data(
    experiment_dir,
    data_path: Path = DATA_PATH,
):
    val_size = SPLIT_CONFIG["val_size"]
    test_size = SPLIT_CONFIG["test_size"]

    X, y_binary, trial_ids = load_v1_data(
        data_path
    )

    # Each trial is homogeneous: all windows from 1 trial share 1 label
    unique_trials = np.unique(trial_ids)

    trial_labels = np.array(
        [
            y_binary[trial_ids == trial][0]
            for trial in unique_trials
        ]
    )

    print(f"[INFO] Total {len(unique_trials)} unique trials")

    train_trials, temp_trials, train_lbl, temp_lbl = (
        train_test_split(
            unique_trials,
            trial_labels,
            test_size=(val_size + test_size),
            random_state=RANDOM_SEED,
            stratify=trial_labels,
        )
    )

    val_trials, test_trials = train_test_split(
        temp_trials,
        test_size=test_size / (val_size + test_size),
        random_state=RANDOM_SEED,
        stratify=temp_lbl,
    )

    assert not (set(train_trials) & set(val_trials)), "Trial leak: train & val"
    assert not (set(train_trials) & set(test_trials)), "Trial leak: train & test"
    assert not (set(val_trials) & set(test_trials)), "Trial leak: val & test"

    train_mask = np.isin(trial_ids, train_trials)
    val_mask = np.isin(trial_ids, val_trials)
    test_mask = np.isin(trial_ids, test_trials)

    X_train, y_train = X[train_mask], y_binary[train_mask]
    X_val, y_val = X[val_mask], y_binary[val_mask]
    X_test, y_test = X[test_mask], y_binary[test_mask]

    print(
        "\n--- DATASET SPLIT RESULT "
        "(per trial, no leakage) ---"
    )

    for name, mask, y in [
        ("Train", train_mask, y_train),
        ("Val", val_mask, y_val),
        ("Test", test_mask, y_test),
    ]:
        n_trial = len(np.unique(trial_ids[mask]))

        print(
            f"{name:5s}: {mask.sum():5d} windows from {n_trial:3d} trials | "
            f"Fall: {int(y.sum())}, Non-Fall: {int((y == 0).sum())}"
        )

    # ========================================================
    # NEW: FEATURE SELECTION (Using Tournament Winner: Manual Variance)
    # ========================================================
    if MODEL_CONFIG.get("use_feature_selection") == "manual_variance":
        import sys
        sys.path.append(str(Path(__file__).resolve().parent.parent))
        from preprocessing.feature_selection.p2_methods.manual_variance import ManualVarianceSelector
        
        k_feats = MODEL_CONFIG["k_features"]
        print(f"\n[INFO] Applying Feature Selection (Manual Variance, k={k_feats})...")
        
        selector = ManualVarianceSelector(k=k_feats)
        selector.fit(X_train, y_train)
        
        # Save the selected indices so C++ firmware knows which channels to keep!
        np.save(experiment_dir / "selected_channels.npy", selector.selected_idx)
        with open(experiment_dir / "selected_channels.txt", "w") as f:
            f.write(",".join(map(str, selector.selected_idx)))
        print(f"[INFO] Selected Channel Indices: {selector.selected_idx}")
        
        def _select(arr):
            n, t, c = arr.shape
            res = []
            for i in range(n):
                res.append(selector.transform(arr[i]))
            return np.array(res)

        X_train = _select(X_train)
        X_val   = _select(X_val)
        X_test  = _select(X_test)
        print(f"[INFO] New X_train shape after selection: {X_train.shape}")

    # StandardScaler: fit ONLY on X_train, per subcarrier/channel
    # (reshape to 2D first so normalization per-channel is consistent across timesteps)
    N_tr, T, C = X_train.shape

    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, C))

    def _scale(arr):
        n, t, c = arr.shape
        return scaler.transform(
            arr.reshape(-1, c)
        ).reshape(n, t, c)

    X_train = _scale(X_train)
    X_val = _scale(X_val)
    X_test = _scale(X_test)

    split_path = experiment_dir / "v1_split.npz"
    scaler_path = experiment_dir / "v1_scaler.joblib"

    np.savez_compressed(
        split_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    joblib.dump(
        scaler,
        scaler_path,
    )

    print(
        f"\n[SUCCESS] Dataset (per trial, scaled) saved to: "
        f"{split_path.resolve()}"
    )

    print(
        f"[SUCCESS] Scaler saved to: "
        f"{scaler_path.resolve()}"
    )


if __name__ == "__main__":
    from config import create_experiment_dir
    experiment_dir = create_experiment_dir()
    prepare_and_split_data(
        experiment_dir=experiment_dir
    )