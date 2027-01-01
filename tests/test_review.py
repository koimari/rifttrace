"""Inspect replay candidates without changing the scan or rewriting existing files."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from rifttrace import replays, review


class ReviewTests(unittest.TestCase):
    def test_window_edges_and_short_matches(self):
        times = list(review._samples(3, 3.5, 3, 3.5))
        self.assertEqual(times, [("Start", 3.1), ("Middle", 3.25), ("End", 3.4)])
        samples = list(review._samples(4, 7, 4.1, 6.9))
        self.assertEqual(samples[0], ("Before", 4))
        self.assertTrue(6.9 <= samples[-1][1] < 7)

    def test_video_and_crop_are_from_the_scanned_recording(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "review"
            video = Path(root) / "source.avi"
            writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10, (96, 64))
            self.assertTrue(writer.isOpened())
            try:
                for i in range(30):
                    frame = np.zeros((64, 96, 3), np.uint8)
                    frame[16:32, 16:48] = 230 if 10 <= i < 20 else 40
                    writer.write(frame)
            finally:
                writer.release()
            with (
                patch.object(replays, "scan", return_value=[(1, 2)]),
                contextlib.redirect_stdout(io.StringIO()) as out,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                replays.main([
                    str(video), "--example-video", "different.mp4", "--at", "20",
                    "--end", "3", "--roi", "16", "16", "32", "16", "--review-dir", str(folder),
                ])
            self.assertEqual(out.getvalue().strip(), "--exclude 1 2")
            sheet = cv2.imread(str(folder / "review-0001.jpg"))
            self.assertEqual(sheet.shape, (1460, 960, 3))
            for row, expected in enumerate([40, 230, 230, 230, 40]):
                for col in (150, 700):
                    self.assertAlmostEqual(sheet[60 + row * 280 + 110, col].mean(), expected, delta=5)

    def test_missing_overlay_preserves_plain_times_and_uses_target_video(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(replays, "scan", return_value=[(3.5, 4.5)]),
            patch.object(replays, "write_reviews") as write,
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            dest = Path(root) / "review"
            replays.main([
                "video.mp4", "--live-at", "1", "--start", "3", "--end", "5",
                "--roi", "10", "10", "30", "30", "--review-dir", str(dest),
            ])
            write.assert_called_once_with(
                Path("video.mp4"), [10, 10, 30, 30], [(3.5, 4.5)], dest, 3, 5
            )
            self.assertEqual(out.getvalue().strip(), "3.5 4.5")

    def test_no_matches_or_existing_directory(self):
        with tempfile.TemporaryDirectory() as root:
            target = Path(root) / "new"
            review.write_reviews("game.mp4", (0, 0, 10, 10), [], target, 0, 1)
            self.assertFalse(target.exists())
            with self.assertRaises(FileExistsError):
                review.write_reviews("game.mp4", (0, 0, 10, 10), [(0, 1)], root, 0, 1)

    def test_wrong_timestamp_fails_before_writing(self):
        cap = Mock()
        cap.read.return_value = True, np.ones((20, 20, 3), np.uint8)
        cap.get.return_value = 0
        with tempfile.TemporaryDirectory() as root, patch.object(cv2, "VideoCapture", return_value=cap):
            target = Path(root) / "out"
            with self.assertRaisesRegex(ValueError, "verify"):
                review.write_reviews("game.mp4", (0, 0, 10, 10), [(4, 5)], target, 0, 8)
            cap.release.assert_called_once()
            self.assertFalse(list(target.iterdir()))
