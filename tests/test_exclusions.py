"""Marked broadcast replays keep their timestamps but cannot supply detections."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyarrow.parquet as pq
import torch

from rifttrace import __main__ as cli
from rifttrace import engine


class ExclusionTests(unittest.TestCase):
    def test_invalid_ranges(self):
        for lo, hi in [("2", "1"), ("4", "4"), ("-1", "0"), ("nan", "1"), ("1", "inf")]:
            argv = [
                "rifttrace",
                "game.mp4",
                "examples/roster.json",
                "--out",
                "paths.parquet",
                "--icons",
                "icons",
                "--map",
                "map.png",
                "--exclude",
                lo,
                hi,
            ]
            with self.subTest(lo=lo, hi=hi), patch.object(sys, "argv", argv):
                with (
                    contextlib.redirect_stderr(io.StringIO()) as err,
                    self.assertRaises(SystemExit),
                ):
                    cli.main()
                self.assertIn("--exclude requires finite video seconds", err.getvalue())

    def test_exclusion_precedes_temporal_sampling_and_survives_recovery(self):
        self.check_exclusion(include_edges=False)

    def test_edge_context_respects_cuts_and_preserves_clock(self):
        self.check_exclusion(include_edges=True)

    def check_exclusion(self, include_edges):
        # This clip starts at 10.1 s. A replay crosses the decoder batch boundary.
        start = 10.1
        # Give each accepted frame a distinct intensity so we can tell whether
        # a temporal neighbor came from the other side of the single-tick cut.
        frames = np.full((20, 32, 32, 3), np.arange(20, dtype=np.uint8)[:, None, None, None])
        frames[7:12] = 255
        frames[14] = 255
        batches = [(np.arange(i, i + 10), None, frames[i : i + 10]) for i in (0, 10)]
        players = [dict(participant_id=i + 1, champion=str(i)) for i in range(10)]
        model, gate, runner = Mock(), Mock(), Mock()
        model.encode_prototypes.return_value = (None, None)
        gate.is_live_batch.side_effect = lambda images: np.ones(len(images), dtype=bool)

        def observe(clips, ids, **kwargs):
            self.assertFalse((clips == 1).any(), "A replay pixel reached the detector")
            observed = (clips[:, :, 0, 0, 0] * 255).round().int().tolist()
            runs = [range(7), range(12, 14), range(15, 20)]
            for center, samples in zip(ids, observed, strict=True):
                run = next(r for r in runs if center in r)
                expected = [i if i in run else center for i in (center - 3, center, center + 3)]
                self.assertEqual(samples, expected, f"Detector clip crossed a cut at {center}")
            keys = (
                "scores",
                "reid_sim",
                "reid_margin",
                "fused_score",
                "cx_px",
                "cy_px",
                "x_norm",
                "y_norm",
            )
            return {"crop_count": 0, **{key: torch.zeros(len(ids), 10, 4) for key in keys}}

        runner.process_chunk.side_effect = observe
        with (
            patch.object(engine, "build_proto_icons", return_value=np.zeros((10, 3, 32, 32))),
            patch.object(engine, "_calibrate_gate", return_value=gate),
            patch.object(engine, "BatchedWorldModelRunner", return_value=runner),
            patch.object(engine, "iter_minimap_batches", return_value=iter(batches)),
        ):
            peaks, fis, n, *_ = engine.extract_candidates(
                model,
                True,
                torch.device("cpu"),
                None,
                players,
                {},
                start,
                start + 2,
                np.zeros((260, 260, 3), dtype=np.uint8),
                use_bank=False,
                exclude=[(11.5, 11.6), (10.8, 11.1), (11.0, 11.3)],
                include_edges=include_edges,
            )
        self.assertEqual(n, 20)
        expected = [3, 4, 5, 6, 12, 13, 15, 16]
        if include_edges:
            expected = [0, 1, 2, *expected, 17, 18, 19]
        self.assertEqual(fis, expected)
        xy = np.full((len(fis), 10, 2), np.nan)
        xy[fis.index(6)] = 1000
        xy, kind, scores = cli.recover(xy, np.ones(xy.shape[:2]), np.array(fis))
        xy = cli.refine_gaps(xy, kind, scores, peaks, fis)
        self.assertEqual(kind[fis.index(12), 0], 0, "Recovery crossed the replay")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paths.parquet"
            cli.export(path, players, start, n, fis, xy, kind, scores, 5)
            data = pq.read_table(path)
        self.assertEqual(data["video_ms"].to_pylist()[::10], [10100, 10600, 11100, 11600])
        self.assertEqual(
            data["source"].to_pylist()[::10],
            ["held" if include_edges else "unavailable", "held", "unavailable", "missing"],
        )
        self.assertEqual(data["confidence"][20].as_py(), 0)
        self.assertIsNone(data["x"][20].as_py())

    def test_short_clip_has_no_synthetic_centers(self):
        players = [dict(participant_id=i + 1) for i in range(10)]
        model = Mock()
        model.encode_prototypes.return_value = (None, None)
        frames = np.full((2, 32, 32, 3), 90, dtype=np.uint8)
        batches = [([i], None, frames[i : i + 1]) for i in range(2)]
        with (
            patch.object(engine, "build_proto_icons", return_value=np.zeros((10, 3, 32, 32))),
            patch.object(engine, "_calibrate_gate") as gate,
            patch.object(engine, "BatchedWorldModelRunner") as runner,
            patch.object(engine, "iter_minimap_batches", return_value=iter(batches)),
        ):
            gate.return_value.is_live_batch.side_effect = [np.array([False]), np.array([True])]
            keys = ("scores", "reid_sim", "reid_margin", "fused_score", "cx_px", "cy_px",
                    "x_norm", "y_norm")
            process = runner.return_value.process_chunk
            process.return_value = {"crop_count": 0, **{k: torch.zeros(1, 10, 4) for k in keys}}
            _, ids, count, *_ = engine.extract_candidates(
                model, True, torch.device("cpu"), None, players, {}, 0, 0.2,
                np.zeros((260, 260, 3), np.uint8), include_edges=True, use_bank=False,
            )
        self.assertEqual((ids, count), ([1], 2))
        process.assert_called_once()
        clips = process.call_args.args[0]
        self.assertEqual(clips.shape[:2], (1, 3))
        torch.testing.assert_close(clips, torch.full_like(clips, 90 / 255))
