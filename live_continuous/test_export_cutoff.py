"""Contract tests for exporting cutoff-specific CNN-GRU artifacts."""

import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from .export import export


class ExportCutoffTests(unittest.TestCase):
    def test_exports_supported_nondefault_cutoffs(self):
        for cutoff in (15.0, 20.0):
            with self.subTest(cutoff=cutoff), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                experiment = root / "experiment"
                seed_dir = experiment / "seed_42"
                seed_dir.mkdir(parents=True)
                config = {
                    "data": {
                        "source": "preprocessing/processed/example/manual_labels/filtered_windows.npz",
                        "label_rule": "manual overlap >= 0.5s",
                    },
                    "model": {
                        "in_channels": 56,
                        "gru_num_layers": 1,
                        "bidirectional": False,
                    },
                    "preprocessing": {
                        "butterworth_cutoff_hz": cutoff,
                        "target_fs_hz": 100,
                        "window_sec": 1.5,
                        "stride_sec": 0.25,
                        "target_samples": 150,
                    },
                    "training": {
                        "random_seed": 42,
                        "classification_threshold": 0.5,
                    },
                    "split": {"split_seed": 42},
                }
                (seed_dir / "config.json").write_text(
                    json.dumps(config), encoding="utf-8"
                )
                torch.save({"weight": torch.ones(1)}, seed_dir / "best_model.pt")
                scaler = StandardScaler().fit(np.ones((2, 56)))
                joblib.dump(scaler, experiment / "v1_scaler.joblib")
                split_path = experiment / "split_assignments.csv"
                split_path.write_text("room,person,trial_id,split\n", encoding="utf-8")
                (experiment / "report.json").write_text(
                    json.dumps({
                        "split_assignments": str(split_path),
                        "sources": [{"room": "lab_n207", "person": "person_m"}],
                    }),
                    encoding="utf-8",
                )

                artifact = export(experiment, 42, root / "exported")
                manifest = json.loads(
                    (artifact / "manifest.json").read_text(encoding="utf-8")
                )

                self.assertEqual(
                    manifest["preprocessing"]["butterworth_cutoff_hz"], cutoff
                )
                self.assertEqual(
                    manifest["training_provenance"]["sources"][0]["room"],
                    "lab_n207",
                )


if __name__ == "__main__":
    unittest.main()
