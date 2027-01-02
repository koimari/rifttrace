"""Replay candidates are hints for review, independent of track quality."""

import contextlib
import io
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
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

    def test_fixed_overlay_examples_work_with_one_frame_or_a_stream(self):
        examples = np.stack([self.badge, self.other])
        detector = replays.OverlayMatcher(examples)
        examples.fill(0)  # A decoder may reuse the original buffer.
        frames = np.stack([self.badge, self.other, self.badge * 0, 255 - self.badge])
        expected = [True, True, False, False]
        np.testing.assert_array_equal(detector.match(frames), expected)
        self.assertEqual([detector.matches(frame) for frame in frames], expected)
        frames[2:] = self.other
        np.testing.assert_array_equal(detector.match(frames)[:2], expected[:2])
        np.testing.assert_array_equal(detector.match(frames[:2]), expected[:2])
        self.assertEqual(detector.match(frames[:0]).shape, (0,))
        with self.assertRaisesRegex(ValueError, "finite"):
            detector.matches(np.full(self.badge.shape, np.nan))
        # A prepared matcher must reject a different crop shape, even at equal area.
        with self.assertRaisesRegex(ValueError, "shape"):
            detector.matches(self.badge.reshape(16, 64))

    def test_invalid_overlay_inputs(self):
        for values in [self.badge, self.badge[None, ..., None], np.empty((0, 8, 8))]:
            with self.subTest(shape=values.shape), self.assertRaises(ValueError):
                replays.OverlayMatcher(values)
        with self.assertRaisesRegex(ValueError, "contrast"):
            replays.OverlayMatcher(np.stack([self.badge, self.badge * 0]))

    def test_half_open_ranges_drop_flashes_and_bridge_short_dropouts(self):
        flags = [True] * 5 + [False] * 3 + [True] * 5 + [False] * 4 + [True] * 4
        self.assertEqual(replays.intervals(flags), [(0, 13)])
        self.assertEqual(replays.intervals(flags + [True]), [(0, 13), (17, 22)])
        self.assertEqual(replays.intervals([]), [])

    def test_fractional_scan_matches_the_export_clock_at_both_boundaries(self):
        def batches(path, roi, target_fps, start_s, end_s, **kwargs):
            frames = [self.other] * 2 + [self.badge] * 9 + [self.other] * 2
            if start_s == 2:
                frames = [self.badge]
            yield None, None, np.repeat(np.stack(frames)[..., None], 3, axis=3)

        with (
            patch.object(replays, "probe_video") as probe,
            patch.object(replays, "iter_minimap_batches", side_effect=batches),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            probe.return_value = SimpleNamespace(width=64, height=64, duration_s=3)
            replays.main([
                "game.mp4", "--at", "2", "--roi", "0", "0", "32", "32",
                "--start", "0.1", "--end", "1.4", "--json",
            ])
        span, = json.loads(out.getvalue())["intervals"]
        # A caller applying the JSON directly must drop the first replay
        # sample and keep the first live sample at the exclusive end.
        times = (100 + np.arange(13) * 100) / 1000
        covered = (times >= span["start_s"]) & (times < span["end_s"])
        np.testing.assert_array_equal(np.flatnonzero(covered), np.arange(2, 11))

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
            with contextlib.redirect_stdout(io.StringIO()) as out:
                replays.main([str(path), "--at", "0.8", "--roi", "8", "10", "32", "32", "--json"])
            self.assertEqual(json.loads(out.getvalue())["intervals"], [
                {"start_s": 0.5, "end_s": 1.2},
                {"start_s": 3.0, "end_s": 4.2},
            ])
            # The three-frame return at 2.0 s is short enough to bridge.
            missing = replays.scan(path, (8, 10, 32, 32), [0.8], missing=True)
            self.assertEqual(missing, [(0, 0.5), (1.2, 3.0), (4.2, 5.0)])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_two_live_regions_review_the_same_frames(self):
        video = np.zeros((30, 64, 96), dtype=np.uint8)
        video[:10, 8:40, 8:40] = self.badge
        video[:20, 8:40, 56:88] = self.other
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "two.mkv"
            reviews = Path(folder) / "reviews"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "rawvideo", "-s", "96x64", "-pix_fmt", "gray",
                 "-r", "10", "-i", "-", "-c:v", "ffv1", str(path)],
                input=video.tobytes(), check=True,
            )
            self.assertEqual(
                replays.scan(path, (8, 8, 32, 32), [0.5], missing=True), [(1.0, 3.0)]
            )
            with (
                contextlib.redirect_stdout(io.StringIO()) as out,
                contextlib.redirect_stderr(io.StringIO()),
            ):
                replays.main([
                    str(path), "--live-at", "0.5", "--roi", "8", "8", "32", "32",
                    "--second-live-roi", "56", "8", "32", "32", "--review-dir", str(reviews),
                ])
            self.assertEqual(out.getvalue().strip(), "2.0 3.0")
            sheet = cv2.imdecode(
                np.frombuffer((reviews / "review-0001.jpg").read_bytes(), np.uint8),
                cv2.IMREAD_GRAYSCALE,
            )
            self.assertEqual(sheet.shape, (1180, 1390))
            # Before the gap, only the right symbol remains. Both are gone at the start.
            self.assertLess(sheet[120:300, 530:722].max(), 10)
            self.assertGreater(sheet[120:300, 960:1152].max(), 150)
            self.assertLess(sheet[400:580, 960:1152].max(), 10)

    def test_missing_live_overlay_accepts_any_design_across_batches(self):
        def batches(path, roi, target_fps, start_s, end_s, **kwargs):
            if start_s == 2:
                chunks = [[self.badge]]
            elif start_s == 4:
                chunks = [[self.other]]
            else:
                blank = np.zeros_like(self.badge)
                chunks = [[self.badge] * 5 + [blank] * 3, [blank] * 2 + [self.other] * 5]
            for chunk in chunks:
                yield None, None, np.repeat(np.stack(chunk)[..., None], 3, axis=3)

        with (
            patch.object(replays, "probe_video") as probe,
            patch.object(replays, "iter_minimap_batches", side_effect=batches),
        ):
            probe.return_value = SimpleNamespace(width=64, height=64, duration_s=40)
            spans = replays.scan(
                "game.mp4", (0, 0, 32, 32), [2, 4], 10, 11.5,
                example_video="earlier.mp4", missing=True,
            )
            self.assertEqual(spans, [(10.5, 11.0)])

    def test_missing_overlay_cli_only_lists_review_times(self):
        argv = ["game.mp4", "--live-at", "12", "--live-at", "18", "--roi", "8", "8", "32", "32"]
        with (
            patch.object(replays, "scan", return_value=[(13.1, 16.7)]) as scan,
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()) as err,
        ):
            replays.main(argv)
        self.assertTrue(scan.call_args.kwargs["missing"])
        self.assertEqual(scan.call_args.args[2], [12, 18])
        self.assertEqual(out.getvalue().strip(), "13.1 16.7")
        self.assertIn("review", err.getvalue().lower())
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            replays.main(argv + ["--at", "21"])

    def test_two_live_regions_combine_before_interval_detection(self):
        def batches(path, roi, target_fps, start_s, end_s, **kwargs):
            left = roi["x"] == 0
            symbol = self.badge if left else self.other
            blank = np.zeros_like(symbol)
            if start_s == 1:
                parts = [[symbol]]
            elif left:
                # This region disappears first, then shows the wrong team's logo.
                parts = [[blank] * 6, [self.other] * 4 + [symbol] * 5]
            else:
                parts = [[symbol] * 5, [blank] * 10]
            for part in parts:
                yield None, None, np.repeat(np.stack(part)[..., None], 3, axis=3)

        with (
            patch.object(replays, "probe_video") as probe,
            patch.object(replays, "iter_minimap_batches", side_effect=batches),
            contextlib.redirect_stdout(io.StringIO()) as out,
        ):
            probe.return_value = SimpleNamespace(width=64, height=64, duration_s=40)
            replays.main([
                "game.mp4", "--live-at", "1", "--start", "10", "--end", "11.5",
                "--roi", "0", "0", "32", "32", "--second-live-roi", "32", "0", "32", "32",
                "--json",
            ])
        report = json.loads(out.getvalue())
        self.assertEqual(report["roi_xywh"], [0, 0, 32, 32])
        self.assertEqual(report["second_live_roi_xywh"], [32, 0, 32, 32])
        self.assertEqual(report["intervals"], [{"start_s": 10.5, "end_s": 11.0}])
        self.assertTrue(report["review_required"])

    def test_second_region_requires_live_mode_and_matching_scan_lengths(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            replays.main([
                "game.mp4", "--at", "1", "--roi", "0", "0", "32", "32",
                "--second-live-roi", "32", "0", "32", "32",
            ])

        def batches(path, roi, target_fps, start_s, end_s, **kwargs):
            length = 10 if roi["x"] == 0 else 9
            yield None, None, np.broadcast_to(self.badge[..., None], (length, 32, 32, 3))

        with (
            patch.object(replays, "probe_video") as probe,
            patch.object(replays, "iter_minimap_batches", side_effect=batches),
        ):
            probe.return_value = SimpleNamespace(width=64, height=64, duration_s=40)
            args = ("game.mp4", (0, 0, 32, 32), [1], 2, 3)
            with self.assertRaisesRegex(ValueError, "fit"):
                replays.scan(*args, missing=True, second_live_box=(33, 0, 32, 32))
            with self.assertRaisesRegex(RuntimeError, "length"):
                replays.scan(*args, missing=True, second_live_box=(32, 0, 32, 32))

    def test_short_absences_do_not_create_a_long_gap(self):
        # Four-frame matches and absences are both too short to report.
        images = np.stack(([self.badge] * 4 + [self.other] * 4) * 3)
        batch = np.repeat(images[..., None], 3, axis=3)
        with (
            patch.object(replays, "probe_video") as probe,
            patch.object(replays, "iter_minimap_batches", return_value=[(None, None, batch)]),
        ):
            probe.return_value = SimpleNamespace(width=64, height=64, duration_s=2.4)
            self.assertEqual(replays.scan("game.mp4", (0, 0, 32, 32), [0], missing=True), [])

    def test_separate_example_and_scan_timelines(self):
        target = Path("game.mkv").resolve()
        example = Path("earlier.mkv").resolve()

        def batches(path, roi, target_fps, start_s, end_s, **kwargs):
            if path == example:
                self.assertEqual((start_s, end_s), (12.9, 13))
                frames = [self.badge]
            else:
                self.assertEqual((path, start_s, end_s), (target, 2, 3))
                frames = [self.other] * 2 + [self.badge] * 6 + [self.other] * 2
            yield None, None, np.repeat(np.stack(frames)[..., None], 3, axis=3)

        with (
            patch.object(replays, "probe_video") as probe,
            patch.object(replays, "iter_minimap_batches", side_effect=batches),
            contextlib.redirect_stdout(io.StringIO()) as out,
            contextlib.redirect_stderr(io.StringIO()),
        ):
            info = {
                target: SimpleNamespace(width=640, height=360, duration_s=3),
                example: SimpleNamespace(width=320, height=180, duration_s=13),
            }
            probe.side_effect = info.__getitem__
            replays.main([
                str(target), "--example-video", str(example), "--at", "12.9",
                "--roi", "10", "10", "32", "32", "--start", "2",
            ])
            self.assertEqual(out.getvalue().strip(), "--exclude 2.2 2.8")
            with self.assertRaisesRegex(ValueError, "Badge"):
                replays.scan(target, (300, 0, 32, 32), [1], example_video=example)
            with self.assertRaisesRegex(ValueError, "example"):
                replays.scan(example, (0, 0, 32, 32), [3], example_video=target)
            with self.assertRaisesRegex(ValueError, "window"):
                replays.scan(target, (0, 0, 32, 32), [1], end=4, example_video=example)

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

    def test_json_distinguishes_review_candidates_without_suggesting_exclusions(self):
        for option, kind, spans in [
            ("--at", "badge_match", [(0.25, 0.85), (3.25, 5.75)]),
            ("--live-at", "live_overlay_gap", [(1.25, 2.05)]),
            ("--live-at", "live_overlay_gap", []),
        ]:
            with (
                self.subTest(option=option, spans=spans),
                patch.object(replays, "scan", return_value=spans),
                contextlib.redirect_stdout(io.StringIO()) as out,
            ):
                replays.main(["v.mp4", option, "2", "--roi", "8", "4", "32", "32", "--json"])
                self.assertEqual(json.loads(out.getvalue()), {
                    "kind": kind,
                    "review_required": True,
                    "roi_xywh": [8, 4, 32, 32],
                    "intervals": [{"start_s": a, "end_s": b} for a, b in spans],
                })
