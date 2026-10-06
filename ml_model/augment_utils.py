import numpy as np


def add_jittering(x, noise_level=0.1):
    noise = np.random.normal(loc=0, scale=noise_level, size=x.shape)
    return x + noise


def add_scaling(x, scaling_range=(0.8, 1.2)):
    factor = np.random.uniform(scaling_range[0], scaling_range[1])
    return x * factor


def add_time_shift(x, max_shift=8):
    shift = np.random.randint(-max_shift, max_shift)
    if shift == 0:
        return x.copy()
    shifted = np.empty_like(x)
    if shift > 0:
        shifted[:shift] = x[0]
        shifted[shift:] = x[:-shift]
    else:
        shifted[shift:] = x[-1]
        shifted[:shift] = x[-shift:]
    return shifted


def augment_train_data(X_train, y_train, target_ratio=1.0):
    fall_idx = np.where(y_train == 1)[0]
    non_fall_idx = np.where(y_train == 0)[0]

    num_fall = len(fall_idx)
    num_non_fall = len(non_fall_idx)

    needed = int(num_non_fall * target_ratio) - num_fall
    if needed <= 0:
        return X_train, y_train

    print(f"[INFO] Augmenting Training Data: Increasing Fall samples from {num_fall} to {num_fall + needed}...")

    aug_X, aug_y = [], []
    for _ in range(needed):
        idx = np.random.choice(fall_idx)
        sample = X_train[idx].copy()
        aug_sample = add_jittering(add_scaling(add_time_shift(sample)))
        aug_X.append(aug_sample)
        aug_y.append(1.0)

    X_balanced = np.concatenate([X_train, np.array(aug_X)], axis=0)
    y_balanced = np.concatenate([y_train, np.array(aug_y)], axis=0)

    perm = np.random.permutation(len(y_balanced))
    return X_balanced[perm], y_balanced[perm]