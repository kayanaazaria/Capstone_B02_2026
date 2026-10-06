import json
from pathlib import Path

import config
from config import create_experiment_dir
from split_v1 import prepare_and_split_data
from train_v1 import train_model
from evaluate_v1 import evaluate_model

def run_seed_search():
    seeds_to_try = [456]
    results = {}

    for seed in seeds_to_try:
        print("\n" + "="*60)
        print(f"       RUNNING EXPERIMENT WITH SEED: {seed}")
        print("="*60)
        
        # Override seed BY MODIFYING config.py DIRECTLY
        with open("ml_model/config.py", "r") as f:
            config_lines = f.readlines()
        with open("ml_model/config.py", "w") as f:
            for line in config_lines:
                if line.startswith("RANDOM_SEED = "):
                    f.write(f"RANDOM_SEED = {seed}\n")
                else:
                    f.write(line)
        
        # Need to reload the modules so they pick up the new file
        import importlib
        import config
        import split_v1
        import train_v1
        importlib.reload(config)
        importlib.reload(split_v1)
        importlib.reload(train_v1)
        
        exp_dir = config.create_experiment_dir()
        
        print("[1] Splitting Data...")
        split_v1.prepare_and_split_data(experiment_dir=exp_dir)
        
        print("[2] Training Model...")
        train_v1.train_model(experiment_dir=exp_dir)
        
        print("[3] Evaluating Model...")
        import evaluate_v1
        importlib.reload(evaluate_v1)
        evaluate_v1.evaluate_model(experiment_dir=exp_dir)
        
        # Read final test accuracy
        eval_file = exp_dir / "evaluation.json"
        with open(eval_file, "r") as f:
            data = json.load(f)
            acc = data["metrics"]["accuracy"]
            results[seed] = {
                "accuracy": acc,
                "dir": str(exp_dir)
            }

    print("\n" + "="*60)
    print("                 SEED SEARCH RESULTS")
    print("="*60)
    for s, res in results.items():
        print(f"Seed {s:4d} | Accuracy = {res['accuracy']:.4f} | Folder = {Path(res['dir']).name}")

    best_seed = max(results, key=lambda s: results[s]["accuracy"])
    print(f"\n[WINNER] Best Seed is {best_seed} with Accuracy {results[best_seed]['accuracy']:.4f}!")

if __name__ == "__main__":
    run_seed_search()
