import argparse

from config import (
    MODEL_NAME,
    TRAINING_CONFIG,
    create_experiment_dir,
    resolve_model_name,
)
from models import MODEL_NAMES
from split_v1 import prepare_and_split_data
from train_v1 import train_model
from evaluate_v1 import evaluate_model

def run_experiment(model_name=None, epochs=None):
    model_name = resolve_model_name(model_name)

    print("=" * 60)
    print(f"           V1 {model_name} EXPERIMENT")
    print("=" * 60)

    # 1. Create one experiment directory
    experiment_dir = create_experiment_dir(model_name=model_name)

    print(
        f"\n[INFO] Experiment created: "
        f"{experiment_dir.name}"
    )

    # 2. Prepare data
    print("\n" + "=" * 60)
    print("STEP 1 — DATA SPLIT")
    print("=" * 60)

    prepare_and_split_data(
        experiment_dir=experiment_dir
    )

    # 3. Train model
    print("\n" + "=" * 60)
    print("STEP 2 — MODEL TRAINING")
    print("=" * 60)

    train_model(
        experiment_dir=experiment_dir,
        model_name=model_name,
        epochs=epochs,
    )

    # 4. Evaluate model
    print("\n" + "=" * 60)
    print("STEP 3 — MODEL EVALUATION")
    print("=" * 60)

    evaluate_model(
        experiment_dir=experiment_dir
    )

    print("\n" + "=" * 60)
    print("           EXPERIMENT COMPLETE")
    print("=" * 60)

    print(
        f"\n[SUCCESS] Experiment saved to:\n"
        f"{experiment_dir.resolve()}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--augment",
        action="store_true",
        help="Aktifkan augmentasi data saat training",
    )
    parser.add_argument(
        "--model",
        choices=MODEL_NAMES,
        default=MODEL_NAME,
        help=f"Model architecture (default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override TRAINING_CONFIG['epochs']",
    )
    args = parser.parse_args()

    TRAINING_CONFIG["augmentation"] = args.augment

    run_experiment(model_name=args.model, epochs=args.epochs)
