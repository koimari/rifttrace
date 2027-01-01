"""Unmarked footage must drive the crop, the background and the live gate."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from rifttrace import auto_roi, engine
from rifttrace.auto_roi import _calibration_frames, _unmarked_indices


class CalibrationTests(unittest.TestCase):
    def test_half_open_overlapping_ranges_and_clip_limits(self):
        cuts = [(2.0, 2.4), (1.5, 2.1), (1.6, 1.9), (4.0, 8.0), (0, 0.2)]
        ids = _unmarked_indices(50, 10, np.linspace(0, 1, 100), cuts, 1.21, 2.61)
        self.assertEqual(ids.tolist(), [13, 14, 24, 25, 26])

    def test_fractional_source_rate(self):
        fps = 60000 / 1001
        ids = _unmarked_indices(300, fps, np.linspace(0, 1, 20), [(0, 119 / fps), (2.002, 9)])
        self.assertEqual(ids.tolist(), [119])

    def test_no_fallback_to_excluded_frames(self):
        with self.assertRaisesRegex(ValueError, "No frames remain"):
            _unmarked_indices(100, 10, np.ones(2), [(1, 4), (4, 6)], 2, 6)
        for count, fps in [(0, 10), (100, 0)]:
            with self.assertRaisesRegex(ValueError, "frame count and frame rate"):
                _unmarked_indices(count, fps, np.ones(2), [(0, 1)])

    def test_failed_or_inaccurate_seek_cannot_supply_a_sample(self):
        cap = Mock()
        cap.get.side_effect = {
            cv2.CAP_PROP_FRAME_COUNT: 50,
            cv2.CAP_PROP_FPS: 10,
            cv2.CAP_PROP_POS_FRAMES: 2,
        }.get
        cap.set.side_effect = [False, True]
        cap.read.return_value = True, np.ones((2, 2, 3))
        self.assertEqual(list(_calibration_frames(cap, np.array([0, 1]), [(0, 1)])), [])
        cap.read.assert_called_once()

    def test_unmarked_pixels_drive_background_and_gate(self):
        # Two seconds of bright replay would otherwise dominate the three-second clip.
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "clip.avi"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
            self.assertTrue(writer.isOpened())
            try:
                for i in range(30):
                    value = 220 if 5 <= i < 25 else 40
                    writer.write(np.full((64, 64, 3), value, dtype=np.uint8))
            finally:
                writer.release()

            cuts = [(1, 2.5), (0.5, 1.5)]
            reference = Path(temp) / "map.png"
            cv2.imwrite(str(reference), np.zeros((32, 32, 3), np.uint8))
            with self.assertRaisesRegex(ValueError, "No frames remain"):
                auto_roi.detect_minimap_roi(path, reference, exclude=[(0, 3)])
            roi = dict(x=0, y=0, w=64, h=64)
            unfiltered, _ = auto_roi.compute_clean_median_bg(path, roi, n_samples=30)
            self.assertGreater(unfiltered.mean(), 200)
            bg, _ = auto_roi.compute_clean_median_bg(path, roi, n_samples=30, exclude=cuts)
            self.assertLess(bg.max(), 50)
            with patch.object(engine, "LiveMinimapGate") as gate:
                engine._calibrate_gate(path, roi, 0.3, 2.8, bg, exclude=cuts)
                samples = gate.return_value.calibrate.call_args.args[0]
                self.assertEqual(len(samples), 5)
                self.assertLess(np.max(samples), 50)
            with self.assertRaisesRegex(ValueError, "No frames remain"):
                engine._calibrate_gate(path, roi, 1, 2, bg, exclude=cuts)
