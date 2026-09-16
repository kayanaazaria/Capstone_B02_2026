from pathlib import Path
import json

import matplotlib
from pendulum import datetime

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

EXPERIMENT_NAME = "v1_baseline_20260916_2344"
EXPERIMENT_DIR = Path("experiments") / EXPERIMENT_NAME

MODEL_PATH = EXPERIMENT_DIR / "best_model.pt"
CONFIG_PATH = EXPERIMENT_DIR / "config.json"
EVALUATION_PATH = EXPERIMENT_DIR / "evaluation.json"
CONFUSION_MATRIX_PATH = EXPERIMENT_DIR / "confusion_matrix.png"


def evaluate_model():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"[INFO] Evaluating using device: {device}")
    print(f"[INFO] Experiment: {EXPERIMENT_NAME}")

    # 1. Load Test Set Data
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"File {DATA_PATH} not found."
        )

    data = np.load(DATA_PATH)

    X_test, y_test = data["X_test"], data["y_test"]

    print(
        f"[INFO] Test data shape: {X_test.shape}"
    )

    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.float32),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
    )

    # 2. Load Experiment Configuration
    threshold = 0.5

    if CONFIG_PATH.exists():
        with open(
            CONFIG_PATH,
            "r",
            encoding="utf-8",
        ) as f:
            config = json.load(f)

        threshold = config["training"].get(
            "classification_threshold",
            0.5,
        )

    # 3. Load Model Checkpoint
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

    # 4. Predict on Test Data
    all_probs = []
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b = X_b.to(device)

            logits = model(X_b)

            probs = torch.sigmoid(logits)

            preds = (
                (probs >= threshold)
                .float()
                .cpu()
                .numpy()
            )

            all_probs.extend(
                probs.cpu().numpy()
            )

            all_preds.extend(preds)
            all_targets.extend(
                y_b.numpy()
            )

    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # 5. Compute Evaluation Metrics
    cm = confusion_matrix(
        all_targets,
        all_preds,
    )

    tn, fp, fn, tp = cm.ravel()

    acc = accuracy_score(
        all_targets,
        all_preds,
    )

    report = classification_report(
        all_targets,
        all_preds,
        target_names=[
            "Non-Fall (0)",
            "Fall (1)",
        ],
        digits=4,
        output_dict=True,
    )

    fall_precision = report["Fall (1)"]["precision"]
    fall_recall = report["Fall (1)"]["recall"]
    fall_f1 = report["Fall (1)"]["f1-score"]

    non_fall_precision = report["Non-Fall (0)"]["precision"]
    non_fall_recall = report["Non-Fall (0)"]["recall"]
    non_fall_f1 = report["Non-Fall (0)"]["f1-score"]

    # 6. Save Evaluation JSON
    evaluation = {
        "experiment_name": EXPERIMENT_NAME,
        "test_data": {
            "source": str(DATA_PATH),
            "windows": int(len(y_test)),
            "shape": list(X_test.shape),
            "evaluation_unit": "window",
        },
        "classification_threshold": float(threshold),

        "metrics": {
            "accuracy": float(acc),

            "non_fall_precision": float(non_fall_precision),
            "non_fall_recall": float(non_fall_recall),
            "non_fall_f1": float(non_fall_f1),

            "fall_precision": float(fall_precision),
            "fall_recall": float(fall_recall),
            "fall_f1": float(fall_f1),
        },

        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }

    with open(
        EVALUATION_PATH,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            evaluation,
            f,
            indent=4,
        )

    # 7. Print Results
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

    # 8. Plot & Save Image
    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    im = ax.imshow(
        cm,
        cmap="Blues",
    )

    # Add value labels inside the matrix cells
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                ),
                fontsize=14,
                fontweight="bold",
            )

    ax.set_xticks(
        np.arange(len(target_names))
    )

    ax.set_yticks(
        np.arange(len(target_names))
    )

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

    plt.savefig(
        CONFUSION_MATRIX_PATH,
        dpi=300,
    )

    plt.close()

    print(
        f"\n[SUCCESS] Evaluation saved to: "
        f"{EVALUATION_PATH.resolve()}"
    )

    print(
        f"[SUCCESS] Confusion Matrix saved to: "
        f"{CONFUSION_MATRIX_PATH.resolve()}"
    )


if __name__ == "__main__":
    evaluate_model()