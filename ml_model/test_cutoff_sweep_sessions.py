"""Tests for pooling cutoff sweep replay metrics."""

import unittest

from ml_model.evaluate_cutoff_sweep_sessions import (
    SESSIONS,
    metric_totals,
    resolve_session_paths,
)


class CutoffSweepMetricTests(unittest.TestCase):
    def test_fixed_session_inventory_resolves_csi_and_annotations(self):
        resolved = resolve_session_paths()

        self.assertEqual(len(resolved), 7)
        self.assertEqual(set(resolved), {name for name, _ in SESSIONS})
        for paths in resolved.values():
            self.assertTrue(paths["csv_path"].is_file())
            self.assertTrue(paths["events_path"].is_file())

    def test_pools_counts_before_calculating_rates(self):
        reports = [
            {
                "fall_events": 2,
                "detected_fall_events": 1,
                "false_alarms": 3,
                "nonfall_hours": 0.5,
                "quality_blocked_windows": 1,
                "scored_windows": 10,
                "window_confusion": {"tp": 2, "fp": 3, "tn": 4, "fn": 1},
            },
            {
                "fall_events": 1,
                "detected_fall_events": 1,
                "false_alarms": 1,
                "nonfall_hours": 1.5,
                "quality_blocked_windows": 2,
                "scored_windows": 5,
                "window_confusion": {"tp": 1, "fp": 1, "tn": 2, "fn": 1},
            },
        ]

        result = metric_totals(reports)

        self.assertEqual(result["fall_events"], 3)
        self.assertEqual(result["detected_fall_events"], 2)
        self.assertAlmostEqual(result["event_recall"], 2 / 3)
        self.assertAlmostEqual(result["false_alarms_per_nonfall_hour"], 2)
        self.assertEqual(result["window_confusion"], {
            "tp": 3, "fp": 4, "tn": 6, "fn": 2,
        })
        self.assertAlmostEqual(result["window_f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
