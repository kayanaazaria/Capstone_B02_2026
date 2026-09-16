from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import torch
from torch.utils.data import DataLoader, TensorDataset

from model import CNN1D_GRU_FallDetector


DATA_PATH = Path("../preprocessing/processed/v1/shared_filtered/v1_split.npz")
MODEL_PATH = Path("../models_checkpoints/best_model_v1.pt")


def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Evaluating using device: {device}")

    # 1. Load Test Set Data
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"File {DATA_PATH} not found. Run split_v1.py first."
        )

    data = np.load(DATA_PATH)

    X_test, y_test = data["X_test"], data["y_test"]

    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
    )

    # 2. Load Model Checkpoint
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint {MODEL_PATH} not found. "
            f"Run train_v1.py first."
        )

    model = CNN1D_GRU_FallDetector().to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device,
        )
    )

    model.eval()

    # 3. Predict on Test Data
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b = X_b.to(device)

            logits = model(X_b)
            probs = torch.sigmoid(logits)

            preds = (
                (probs >= 0.5)
                .float()
                .cpu()
                .numpy()
            )

            all_preds.extend(preds)
            all_targets.extend(y_b.numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # 4. Compute Evaluation Metrics & Accuracy
    cm = confusion_matrix(
        all_targets,
        all_preds,
    )

    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(
        all_targets,
        all_preds,
    )

    print("\n" + "=" * 55)
    print("      1D-CNN + GRU MODEL EVALUATION (v1 TEST SET)")
    print("=" * 55)

    print(
        f"\nOVERALL ACCURACY: {acc * 100:.2f}% "
        f"({np.sum(all_preds == all_targets)} / "
        f"{len(all_targets)} correct)"
    )

    print("\n--- CONFUSION MATRIX ---")
    print(f"True Negative (Non-Fall correct)  : {tn}")
    print(f"False Positive (False Alarm)      : {fp}")
    print(f"False Negative (Missed Fall)      : {fn}")
    print(f"True Positive (Fall Detected)     : {tp}")

    print("\n--- CLASSIFICATION REPORT ---")

    target_names = [
        "Non-Fall (0)",
        "Fall (1)",
    ]

    print(
        classification_report(
            all_targets,
            all_preds,
            target_names=target_names,
            digits=4,
        )
    )

    # 5. Plot & Save Image
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(cm, cmap="Blues")

    # Add value labels inside the matrix cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white"
                if cm[i, j] > cm.max() / 2
                else "black",
                fontsize=14,
                fontweight="bold",
            )

    ax.set_xticks(np.arange(len(target_names)))
    ax.set_yticks(np.arange(len(target_names)))

    ax.set_xticklabels(target_names)
    ax.set_yticklabels(target_names)

    plt.title(
        f"Confusion Matrix - v1 CNN-GRU\n"
        f"(Accuracy: {acc * 100:.2f}%)",
        fontsize=11,
        pad=12,
        fontweight="bold",
    )

    plt.xlabel(
        "Predicted Label",
        fontsize=10,
        labelpad=8,
    )

    plt.ylabel(
        "True Label",
        fontsize=10,
        labelpad=8,
    )

    plt.tight_layout()

    save_path = Path("confusion_matrix_v1_test_set.png")

    plt.savefig(
        save_path,
        dpi=300,
    )

    plt.close()

    print(
        f"\n[SUCCESS] Confusion Matrix image saved to: "
        f"{save_path.resolve()}"
    )


if __name__ == "__main__":
    evaluate_model()