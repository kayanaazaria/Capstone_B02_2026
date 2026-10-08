import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    DATA_PATH,
    SPLIT_SEED,
    SPLIT_CONFIG,
    PREPROCESSING_CONFIG,
    MODEL_CONFIG,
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

    manifest_path = data_path.parent.parent / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Preprocessing manifest not found beside dataset: {manifest_path}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_manifest = {
        "butter_cutoff_hz": PREPROCESSING_CONFIG["butterworth_cutoff_hz"],
        "butter_order": PREPROCESSING_CONFIG["butterworth_order"],
        "dc_ema_tau_sec": PREPROCESSING_CONFIG["dc_ema_tau_sec"],
        "window_sec": PREPROCESSING_CONFIG["window_sec"],
        "stride_sec": PREPROCESSING_CONFIG["stride_sec"],
    }
    for key, expected in expected_manifest.items():
        actual = manifest.get(key)
        if actual is None or not np.isclose(float(actual), float(expected)):
            raise ValueError(
                f"Preprocessing manifest mismatch for {key}: "
                f"expected {expected}, found {actual} in {manifest_path}"
            )
    expected_shape = [
        PREPROCESSING_CONFIG["target_samples"],
        MODEL_CONFIG["in_channels"],
    ]
    if manifest.get("filtered_window_shape") != expected_shape:
        raise ValueError(
            "Preprocessing manifest mismatch for filtered_window_shape: "
            f"expected {expected_shape}, found "
            f"{manifest.get('filtered_window_shape')}"
        )
    print(f"[INFO] Verified preprocessing manifest: {manifest_path}")

    data = np.load(data_path, allow_pickle=True)

    X = data["X"]
    activity_labels = data["y"]
    trial_ids = data["trial_id"]

    if "y_binary" in data.files:
        y_binary = data["y_binary"].astype(np.int64)
        label_source = "manual per-window y_binary"
    else:
        y_binary = to_binary(activity_labels)
        label_source = "activity folder fallback"

    if X.ndim != 3:
        raise ValueError(
            f"Expected 3D input (N, T, C), got {X.shape}"
        )

    expected_timesteps = PREPROCESSING_CONFIG["target_samples"]
    expected_channels = MODEL_CONFIG["in_channels"]

    if X.shape[1] != expected_timesteps:
        raise ValueError(
            f"Expected {expected_timesteps} timesteps, got {X.shape[1]}"
        )

    if X.shape[2] != expected_channels:
        raise ValueError(
            f"Expected {expected_channels} CSI channels, got {X.shape[2]}"
    )

    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("V1 data contains NaN or Inf values.")

    if (
        len(X) != len(activity_labels)
        or len(X) != len(trial_ids)
        or len(X) != len(y_binary)
    ):
        raise ValueError(
            "X, y, y_binary, and trial_id must have the same number of windows."
        )

    if not np.isin(y_binary, [-1, 0, 1]).all():
        raise ValueError("Manual binary labels may contain only -1, 0, and 1.")

    ambiguous_count = int(np.sum(y_binary == -1))
    if ambiguous_count:
        keep = y_binary != -1
        X = X[keep]
        activity_labels = activity_labels[keep]
        trial_ids = trial_ids[keep]
        y_binary = y_binary[keep]
        print(
            f"[INFO] Excluded {ambiguous_count} ambiguous boundary windows "
            "(y_binary=-1)"
        )

    if not len(X):
        raise ValueError("No labeled windows remain after excluding ambiguous data.")

    print(f"[INFO] Loaded {len(X)} windows")
    print(f"[INFO] Window shape: {X.shape}")
    print(f"[INFO] Unique trials: {len(np.unique(trial_ids))}")
    print(f"[INFO] Label source: {label_source}")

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

    # Keep every window from one trial in the same split. A manually labeled
    # fall trial can contain both fall and non-fall windows, so stratify the
    # trial as fall when any of its retained windows is positive.
    unique_trials = np.unique(trial_ids)

    trial_labels = np.array(
        [
            y_binary[trial_ids == trial].max()
            for trial in unique_trials
        ]
    )

    print(f"[INFO] Total {len(unique_trials)} unique trials")

    train_trials, temp_trials, train_lbl, temp_lbl = (
        train_test_split(
            unique_trials,
            trial_labels,
            test_size=(val_size + test_size),
            random_state=SPLIT_SEED,
            stratify=trial_labels,
        )
    )

    val_trials, test_trials = train_test_split(
        temp_trials,
        test_size=test_size / (val_size + test_size),
        random_state=SPLIT_SEED,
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
