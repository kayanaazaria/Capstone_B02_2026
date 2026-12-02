"""Contract tests for cutoff-specific live preprocessing."""

import unittest

import numpy as np

from .packets import Packet
from .stream import StreamPreprocessor, butter4_sos


class StreamCutoffTests(unittest.TestCase):
    def test_selected_cutoff_configures_filter_coefficients(self):
        stream = StreamPreprocessor(fs_hz=100, butter_cutoff_hz=15)
        np.testing.assert_allclose(stream.sos, butter4_sos(100, 15))
        self.assertFalse(np.allclose(stream.sos, butter4_sos(100, 10)))

    def test_long_gap_reset_preserves_selected_cutoff(self):
        stream = StreamPreprocessor(fs_hz=100, butter_cutoff_hz=20)
        amp = np.ones(56, dtype=np.float64)
        stream.push(Packet(0, 0, None, amp))
        stream.push(Packet(1_100_000, 1, None, amp))
        np.testing.assert_allclose(stream.sos, butter4_sos(100, 20))


if __name__ == "__main__":
    unittest.main()
