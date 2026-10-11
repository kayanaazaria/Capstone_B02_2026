from config import (
    create_experiment_dir,
    SPLIT_SEED,
    TRAINING_SEED,
)
from split_v1 import prepare_and_split_data
from train_v1 import train_model
from evaluate_v1 import evaluate_model

def run_experiment():
    print("=" * 60)
    print("           V1 CNN-GRU EXPERIMENT")
    print("=" * 60)

    print(f"[INFO] Split seed:    {SPLIT_SEED}")
    print(f"[INFO] Training seed: {TRAINING_SEED}")

    # 1. Create one experiment directory
    experiment_dir = create_experiment_dir()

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
        experiment_dir=experiment_dir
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
    run_experiment()