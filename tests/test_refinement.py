"""Deterministic examples for the opt-in path refinement mode."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pyarrow.parquet as pq

from rifttrace import __main__ as cli
from rifttrace.refinement import _solve, refine_gaps


class RefinementTests(unittest.TestCase):
    def setUp(self):
        self.frames = np.arange(22)
        self.xy = np.full((22, 10, 2), np.nan)
        self.kind = np.zeros((22, 10), dtype=np.uint8)
        self.score = np.zeros((22, 10))
        self.peaks = np.zeros((8, 22, 10, 4), dtype=np.float32)
        # The champion goes east, then returns to the starting point.
        self.xy[:, 0] = 1000.0
        self.kind[:, 0] = 2
        self.kind[[0, -1], 0] = 1
        self.score[:, 0] = 0.5
        self.peaks[0, :, 0, 0] = 0.5
        self.peaks[3, :, 0, 0] = 0.5
        self.peaks[6:8, :, 0, 0] = 1000 / 148.7
        self.peaks[6, :, 0, 0] += np.minimum(self.frames, 21 - self.frames) * 50 / 148.7

    def refine(self):
        return refine_gaps(self.xy, self.kind, self.score, self.peaks, self.frames)

    def test_recovers_turn_and_preserves_other_sources(self):
        self.xy[10, 1] = 4321
        self.kind[10, 1] = 3
        before = self.xy.copy()
        result = self.refine()
        self.assertGreater(result[10, 0, 0], 1300)
        self.assertLessEqual(result[10, 0, 0], 1500)
        fixed = self.kind != 2
        np.testing.assert_array_equal(result[fixed], before[fixed])
        np.testing.assert_array_equal(self.xy, before)

    def test_unclaimed_evidence_only(self):
        self.kind[:, 1] = 1
        self.xy[:, 1] = self.peaks[6:8, :, 0, 0].T * 148.7
        np.testing.assert_array_equal(self.refine(), self.xy)

    def test_competing_channels(self):
        self.kind[:, 1] = self.kind[:, 0]
        self.xy[:, 1] = self.xy[:, 0]
        self.peaks[:, :, 1] = self.peaks[:, :, 0]
        self.peaks[3, :, 1, 0] = 0.4
        out = self.refine()
        self.assertGreater(out[10, 0, 0], 1300)
        np.testing.assert_array_equal(out[:, 1], self.xy[:, 1])

    def test_cut_isolates_segments(self):
        self.frames[11:] += 30
        expected = self.refine()
        self.peaks[:, 11:] = 0
        self.xy[11:, 0] += 1000
        np.testing.assert_array_equal(expected[:11], self.refine()[:11])

    def test_isolated_peak_does_not_redirect_track(self):
        self.peaks[0, :10] = 0
        self.peaks[0, 11:] = 0
        np.testing.assert_array_equal(self.refine(), self.xy)

    def test_invalid_evidence_cannot_redirect_an_interpolation(self):
        self.peaks[3, :, 0, 0] = np.inf
        original = self.peaks.copy()
        np.testing.assert_array_equal(self.refine(), self.xy)
        np.testing.assert_equal(self.peaks, original)

    def test_dynamic_program_skips_jump_and_duplicate_time(self):
        frames = np.array([0, 5, 5, 10])
        xy = np.array([[0, 0], [1000, 0], [250, 0], [500, 0]])
        order, _ = _solve(frames, xy, np.array([0.0, 1.0, 0.8, 0.0]))
        np.testing.assert_array_equal(order, [0, 2, 3])

    def test_misaligned_inputs(self):
        self.frames[10] = self.frames[9]
        with self.assertRaisesRegex(ValueError, "frame index"):
            self.refine()
        self.frames = np.arange(22)
        self.peaks = self.peaks[:, :-1]
        with self.assertRaisesRegex(ValueError, "Peak array"):
            self.refine()

    def test_long_run_has_a_bounded_search(self):
        n = 300
        kind = np.full((n, 1), 2)
        kind[[0, -1]] = 1
        xy = np.full((n, 1, 2), 1000.0)
        peaks = np.zeros((8, n, 1, 4))
        peaks[0] = 0.6
        peaks[6:8] = 1000 / 148.7
        np.testing.assert_allclose(
            refine_gaps(xy, kind, np.ones_like(kind), peaks, np.arange(n)), xy
        )

    def test_cli_modes_keep_the_same_time_axis(self):
        # Stub only the video/model boundary and direct tracks, then exercise
        # the real recovery, refinement, subsampling and Parquet export.
        observed = self.xy.copy()
        observed[1:-1, 0] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            video = folder / "game.mp4"
            video.touch()
            players = cli.roster(Path("examples/roster.json"), folder)
            for p in players:
                p["icon"].touch()
            outputs = []
            for flags in ([], ["--estimate-gaps"], ["--refine-gaps"]):
                dest = folder / f"{len(outputs)}.parquet"
                argv = [
                    "rifttrace",
                    str(video),
                    "examples/roster.json",
                    "--icons",
                    str(folder),
                    "--out",
                    str(dest),
                    "--device",
                    "cpu",
                    "--hz",
                    "2",
                    "--roi",
                    "0",
                    "0",
                    "260",
                    "260",
                    *flags,
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.object(
                        cli,
                        "probe_video",
                        return_value=SimpleNamespace(width=260, height=260, duration_s=2.2),
                    ),
                    patch.object(cli, "compute_clean_median_bg", return_value=(None, None)),
                    patch.object(cli, "load_checkpoint_v4", return_value=(Mock(), None)),
                    patch.object(
                        cli,
                        "extract_candidates",
                        return_value=(self.peaks, self.frames.tolist(), 22),
                    ),
                    patch.object(cli, "track", return_value=(observed, self.score)),
                    contextlib.redirect_stdout(io.StringIO()),
                ):
                    cli.main()
                outputs.append(pq.read_table(dest))
        direct, basic, refined = outputs
        self.assertIsNone(direct["x"][20].as_py())
        self.assertEqual(basic["x"][20].as_py(), 1000.0)
        self.assertGreater(refined["x"][20].as_py(), 1300.0)
        for col in ("video_ms", "champion", "team", "source", "confidence", "score"):
            self.assertTrue(basic[col].equals(refined[col]), col)
        self.assertEqual(refined["source"][20].as_py(), "interpolated")
        self.assertEqual(refined["video_ms"][20].as_py(), 1000)


if __name__ == "__main__":
    unittest.main()
