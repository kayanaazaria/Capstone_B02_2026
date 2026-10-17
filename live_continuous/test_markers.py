"""Small contract checks for synchronized live activity markers."""

import csv
import tempfile
import unittest
from pathlib import Path

from .mark_client import send_marker
from .markers import MarkerRecorder, MarkerServer


class MarkerTests(unittest.TestCase):
    def test_fall_interval_and_get_up_share_csi_origin(self):
        with tempfile.TemporaryDirectory() as directory:
            events = Path(directory) / "events.csv"
            markers = Path(directory) / "events.markers.csv"
            recorder = MarkerRecorder(events, markers)
            server = MarkerServer("127.0.0.1", 0, recorder)
            server.start()
            try:
                host, port = server.server_address
                self.assertFalse(send_marker(host, port, "start", "fall_forward")["ok"])
                recorder.update_packet(1_000_000, 12)
                started = send_marker(host, port, "start", "fall_forward")
                self.assertTrue(started["ok"])
                self.assertEqual(started["anchor_sec"], 0)
                self.assertEqual(started["anchor_seq"], 12)
                self.assertEqual(send_marker(host, port, "status", None)["active"], "fall_forward")
                self.assertFalse(send_marker(host, port, "start", "walk")["ok"])
                recorder.update_packet(2_250_000, 13)
                self.assertTrue(send_marker(host, port, "end", "fall_forward")["ok"])
                recorder.update_packet(3_000_000, 14)
                self.assertTrue(send_marker(host, port, "instant", "got_up")["ok"])
            finally:
                server.shutdown()
                server.server_close()
                recorder.close()
            with events.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual((rows[0]["event_type"], rows[0]["activity"]),
                             ("fall", "fall_forward"))
            self.assertEqual((rows[0]["start_sec"], rows[0]["end_sec"]), ("0.0", "1.25"))
            self.assertEqual((rows[0]["start_seq"], rows[0]["end_seq"]), ("12", "13"))
            self.assertEqual((rows[1]["event_type"], rows[1]["start_sec"]),
                             ("got_up", "2.0"))
            with markers.open(newline="", encoding="utf-8") as handle:
                raw_rows = list(csv.DictReader(handle))
            self.assertEqual(len(raw_rows), 3)


if __name__ == "__main__":
    unittest.main()
