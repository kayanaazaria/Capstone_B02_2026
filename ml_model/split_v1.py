from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path("../preprocessing/processed/v1/shared_filtered/filtered_windows.npz")


def _find_array(data, possible_names, ndim=None):
    for name in possible_names:
        if name in data:
            arr = data[name]
            if ndim is None or arr.ndim == ndim:
                return arr
    return None


def to_binary(activity_labels):
    """
    Convert activity labels to binary:
    fall_* -> 1
    everything else -> 0
    """
    activity_labels = np.asarray(activity_labels)

    if np.issubdtype(activity_labels.dtype, np.number):
        unique_values = np.unique(activity_labels)

        if set(unique_values).issubset({0, 1}):
            return activity_labels.astype(np.int64)

        raise ValueError(
            "Numeric activity labels were found, but their mapping to "
            "fall/non-fall is not defined."
        )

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

    X = _find_array(
        data,
        ["X", "windows", "filtered_windows", "X_windows"],
        ndim=3,
    )

    if X is None:
        raise ValueError(
            "Could not find the v1 window array in the NPZ file. "
            "Expected a 3D array such as X or windows."
        )

    if X.shape[1:] != (150, 56):
        raise ValueError(
            f"Expected v1 windows with shape (N, 150, 56), got {X.shape}"
        )

    trial_ids = _find_array(
        data,
        ["trial_ids", "trial_id", "y_trial"],
        ndim=1,
    )

    activity_labels = _find_array(
        data,
        ["y", "activity", "activities", "activity_labels", "labels", "y_activity"],
        ndim=1,
    )

    if trial_ids is None:
        raise ValueError(
            "Trial IDs were not found in the v1 NPZ file. "
            "Trial-level splitting requires trial IDs."
        )

    if activity_labels is None:
        raise ValueError(
            "Activity labels were not found in the v1 NPZ file."
        )

    if len(X) != len(trial_ids) or len(X) != len(activity_labels):
        raise ValueError(
            "X, trial_ids, and activity_labels must have the same number of windows."
        )

    y_binary = to_binary(activity_labels)

    print(f"[INFO] Loaded {len(X)} windows")
    print(f"[INFO] Window shape: {X.shape}")
    print(f"[INFO] Unique trials: {len(np.unique(trial_ids))}")

    return X.astype(np.float64), y_binary, trial_ids


def prepare_and_split_data(
    data_path: Path,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
):
    X, y_binary, trial_ids = load_v1_data(data_path)

    # Each trial is homogeneous: all windows from 1 trial share 1 label
    unique_trials = np.unique(trial_ids)
    trial_labels = np.array(
        [y_binary[trial_ids == trial][0] for trial in unique_trials]
    )

    print(f"[INFO] Total {len(unique_trials)} unique trials")

    train_trials, temp_trials, train_lbl, temp_lbl = train_test_split(
        unique_trials,
        trial_labels,
        test_size=(val_size + test_size),
        random_state=random_state,
        stratify=trial_labels,
    )

    val_trials, test_trials = train_test_split(
        temp_trials,
        test_size=test_size / (val_size + test_size),
        random_state=random_state,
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

    print("\n--- DATASET SPLIT RESULT (per trial, no leakage) ---")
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

    # StandardScaler: fit ONLY on X_train, per subcarrier/channel
    # (reshape to 2D first so normalization per-channel is consistent across timesteps)
    N_tr, T, C = X_train.shape

    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, C))

    def _scale(arr):
        n, t, c = arr.shape
        return scaler.transform(arr.reshape(-1, c)).reshape(n, t, c)

    X_train = _scale(X_train)
    X_val = _scale(X_val)
    X_test = _scale(X_test)

    output_dir = data_path.parent

    output_path = output_dir / "v1_split.npz"
    np.savez_compressed(
        output_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    scaler_path = output_dir / "v1_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    print(
        f"\n[SUCCESS] Dataset (per trial, scaled) saved to: "
        f"{output_path.resolve()}"
    )
    print(f"[SUCCESS] Scaler saved to: {scaler_path.resolve()}")


if __name__ == "__main__":
    prepare_and_split_data(DATA_PATH)