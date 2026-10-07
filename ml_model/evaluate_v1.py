import argparse
import json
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

from config import (
    DATA_PATH,
    TRAINING_CONFIG,
    find_latest_experiment,
)
from models import MODEL_NAMES, count_parameters, get_model


def evaluate_model(experiment_dir=None, model_name=None):
    # 1. Find experiment
    if experiment_dir is None:
        experiment_dir = find_latest_experiment(model_name=model_name)

    experiment_dir = Path(experiment_dir)

    model_path = experiment_dir / "best_model.pt"
    config_path = experiment_dir / "config.json"
    evaluation_path = experiment_dir / "evaluation.json"
    confusion_matrix_path = experiment_dir / "confusion_matrix.png"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[INFO] Evaluating using device: {device}")
    print(f"[INFO] Experiment: {experiment_dir.name}")

    # 2. Load Experiment Configuration
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration not found: {config_path}")

    with open(
        config_path,
        "r",
        encoding="utf-8",
    ) as f:
        config = json.load(f)

    # Architecture recorded at training time (legacy dirs -> 1dcnn_gru)
    arch = config.get("model_name") or "1dcnn_gru"

    if model_name is not None and model_name != arch:
        print(
            f"[WARNING] Requested model '{model_name}' but experiment was "
            f"trained with '{arch}'. Using '{arch}'."
        )

    print(f"[INFO] Model: {arch}")

    threshold = config["training"].get(
        "classification_threshold",
        TRAINING_CONFIG["classification_threshold"],
    )

    # --- AMBIL SEED DAN STATUS AUGMENTATION ---
    train_seed = config.get("training", {}).get("random_seed", "N/A")

    aug_config = config.get("training", {}).get("augmentation", False)
    if isinstance(aug_config, bool):
        augmentation_status = "ON" if aug_config else "OFF"
    elif isinstance(aug_config, dict):
        augmentation_status = (
            "ON" if aug_config.get("enabled", True) else "OFF"
        )
    else:
        augmentation_status = "OFF"

    # 3. Load Test Set Data
    split_path = experiment_dir / "v1_split.npz"

    if not split_path.exists():
        raise FileNotFoundError(
            f"File {split_path} not found. Run split_v1.py first."
        )

    data = np.load(split_path)

    X_test = data["X_test"]
    y_test = data["y_test"]

    print(f"[INFO] Test data shape: {X_test.shape}")
    print(f"[INFO] Seed: {train_seed} | Augmentation: {augmentation_status}")

    test_dataset = TensorDataset(
        torch.tensor(
            X_test,
            dtype=torch.float32,
        ),
        torch.tensor(
            y_test,
            dtype=torch.float32,
        ),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=False,
    )

    # 4. Load Model Checkpoint
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint {model_path} not found.")

    model = get_model(arch, model_config=config["model"]).to(device)
    num_parameters = count_parameters(model)

    model.load_state_dict(
        torch.load(
            model_path,
            map_location=device,
        ),
        strict=True,
    )

    model.eval()

    # 5. Predict on Test Data
    all_probs = []
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for X_b, y_b in test_loader:
            X_b = X_b.to(device)

            logits = model(X_b)

            probs = torch.sigmoid(logits)

            preds = (probs >= threshold).float().cpu().numpy()

            all_probs.extend(probs.cpu().numpy())

            all_preds.extend(preds)
            all_targets.extend(y_b.numpy())

    all_probs = np.array(all_probs)
    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)

    # 6. Compute Evaluation Metrics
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

    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0

    # 7. Save Evaluation JSON 
    evaluation = {
        "experiment_name": experiment_dir.name,
        "model_name": arch,
        "num_parameters": int(num_parameters),
        "seed": train_seed,
        "augmentation": augmentation_status,
        "pos_weight_multiplier": config.get("training", {}).get(
            "pos_weight_multiplier", "N/A"
        ),
        "fall_oversample_factor": config.get("training", {}).get(
            "fall_oversample_factor", "N/A"
        ),
        "test_data": {
            "source": str(split_path),
            "windows": int(len(y_test)),
            "shape": list(X_test.shape),
            "evaluation_unit": "window",
        },
        "classification_threshold": float(threshold),
        "metrics": {
            "accuracy": float(acc),
            "non_fall_precision": float(report["Non-Fall (0)"]["precision"]),
            "non_fall_recall": float(report["Non-Fall (0)"]["recall"]),
            "non_fall_f1": float(report["Non-Fall (0)"]["f1-score"]),
            "fall_precision": float(report["Fall (1)"]["precision"]),
            "fall_recall": float(report["Fall (1)"]["recall"]),
            "fall_f1": float(report["Fall (1)"]["f1-score"]),
            "macro_f1": float(report["macro avg"]["f1-score"]),
            "fnr": fnr,
        },
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }

    with open(
        evaluation_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            evaluation,
            f,
            indent=4,
        )

    # 8. Print Results
    print("\n" + "=" * 55)
    print(f"      {arch} MODEL EVALUATION (v1 TEST SET)")
    print("=" * 55)
    print(f"TRAIN SEED          : {train_seed}")
    print(f"AUGMENTATION STATUS : {augmentation_status}")
    print(
        f"OVERALL ACCURACY    : "
        f"{acc * 100:.2f}% "
        f"({np.sum(all_preds == all_targets)} "
        f"/ {len(all_targets)} correct)"
    )

    print("\n--- CONFUSION MATRIX ---")
    print(f"True Negative (Non-Fall correct)  : {tn}")
    print(f"False Positive (False Alarm)      : {fp}")
    print(f"False Negative (Missed Fall)      : {fn}")
    print(f"True Positive (Fall Detected)     : {tp}")

    print("\n--- CLASSIFICATION REPORT ---")

    print(
        classification_report(
            all_targets,
            all_preds,
            target_names=[
                "Non-Fall (0)",
                "Fall (1)",
            ],
            digits=4,
        )
    )

    # 9. Plot & Save Image
    fig, ax = plt.subplots(figsize=(6, 5))

    im = ax.imshow(
        cm,
        cmap="Blues",
    )

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
                fontsize=14,
                fontweight="bold",
            )

    target_names = [
        "Non-Fall (0)",
        "Fall (1)",
    ]

    ax.set_xticks(np.arange(len(target_names)))
    ax.set_yticks(np.arange(len(target_names)))
    ax.set_xticklabels(target_names)
    ax.set_yticklabels(target_names)

    plt.title(
        f"Confusion Matrix - {arch}\n"
        f"Seed: {train_seed} | Augment: {augmentation_status} | Acc: {acc * 100:.2f}%",
        fontsize=10,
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
        confusion_matrix_path,
        dpi=300,
    )

    plt.close()

    print(f"\n[SUCCESS] Evaluation saved to: {evaluation_path.resolve()}")
    print(
        f"[SUCCESS] Confusion Matrix saved to: {confusion_matrix_path.resolve()}"
    )

    return evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-dir",
        default=None,
        help="Experiment dir to evaluate (default: latest experiment)",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default=None,
        help="Pick the latest experiment of this model when no dir is given",
    )
    args = parser.parse_args()

    evaluate_model(
        experiment_dir=Path(args.experiment_dir) if args.experiment_dir else None,
        model_name=args.model,
    )