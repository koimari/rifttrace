"""Replay candidates are hints for review, independent of track quality."""

import contextlib
import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from rifttrace import replays


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.badge = np.zeros((32, 32), dtype=np.uint8)
        self.badge[8:24, 10:22] = 220
        self.other = np.rot90(self.badge).copy()
        self.other[:8, :] = 180

    def test_template_matching_handles_light_changes_and_multiple_designs(self):
        frames = np.stack([self.badge // 2 + 40, self.other, 255 - self.badge, self.badge * 0])
        detected = replays.match(frames, np.stack([self.badge, self.other]))
        np.testing.assert_array_equal(detected, [True, True, False, False])

    def test_reject_featureless_example(self):
        with self.assertRaisesRegex(ValueError, "contrast"):
            replays.match(self.badge[None], (self.badge * 0)[None])

    def test_half_open_ranges_drop_flashes_and_bridge_short_dropouts(self):
        flags = [True] * 5 + [False] * 3 + [True] * 5 + [False] * 4 + [True] * 4
        self.assertEqual(replays.intervals(flags), [(0, 13)])
        self.assertEqual(replays.intervals(flags + [True]), [(0, 13), (17, 22)])
        self.assertEqual(replays.intervals([]), [])

    def test_window_keeps_absolute_video_times_and_crosses_batches(self):
        def batches(path, roi, target_fps, start_s, end_s, **kwargs):
            if start_s == 12.0:
                pieces = [[self.badge] * 2]
            else:
                pieces = [[self.other] * 3 + [self.badge] * 2, [self.badge] * 4 + [self.other]]
            for part in pieces:
                yield None, None, np.repeat(np.stack(part)[..., None], 3, axis=3)

        with (
            patch.object(replays, "probe_video") as probe,
            patch.object(replays, "iter_minimap_batches", side_effect=batches),
        ):
            probe.return_value.width = 640
            probe.return_value.height = 360
            probe.return_value.duration_s = 30
            found = replays.scan("example.mp4", (8, 8, 128, 48), [12], 15, 16)
            self.assertEqual(found, [(15.3, 15.9)])
            for roi, at in [((600, 8, 80, 32), [12]), ((1, 2, 48, 48), [float("nan")])]:
                with self.assertRaises(ValueError):
                    replays.scan("example.mp4", roi, at, 15, 16)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_video_round_trip(self):
        video = np.zeros((50, 64, 96), dtype=np.uint8)
        video[5:12, 10:42, 8:40] = self.badge
        video[30:42, 10:42, 8:40] = self.badge
        video[20:23, 10:42, 8:40] = self.badge
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "generated.mkv"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "rawvideo",
                    "-s",
                    "96x64",
                    "-pix_fmt",
                    "gray",
                    "-r",
                    "10",
                    "-i",
                    "-",
                    "-c:v",
                    "ffv1",
                    str(path),
                ],
                input=video.tobytes(),
                check=True,
            )
            spans = replays.scan(path, (8, 10, 32, 32), [0.8])
            self.assertEqual(spans, [(0.5, 1.2), (3.0, 4.2)])

    def test_truncated_scan_cannot_produce_a_partial_report(self):
        frame = np.repeat(self.badge[None, ..., None], 3, axis=3)
        with (
            patch.object(replays, "probe_video") as probe,
            patch.object(replays, "iter_minimap_batches", return_value=[(None, None, frame)]),
        ):
            probe.return_value.width = probe.return_value.height = 128
            probe.return_value.duration_s = 25
            with self.assertRaisesRegex(RuntimeError, "ended"):
                replays.scan("game.mp4", (0, 0, 64, 32), [2])

    def test_cli_is_advisory(self):
        argv = ["game.mp4", "--at", "21", "--roi", "10", "20", "130", "60"]
        with (
            patch.object(replays, "scan", return_value=[(21.1, 31.2)]),
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            replays.main(argv)
        self.assertEqual(out.getvalue().strip(), "--exclude 21.1 31.2")
        self.assertIn("review", err.getvalue().lower())
