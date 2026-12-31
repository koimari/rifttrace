"""No game files, network, or GPU are needed for these regression tests."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

import rifttrace
from rifttrace.__main__ import export, roster, track
from rifttrace.backbone import px_to_norm
from rifttrace.engine import BatchedWorldModelRunner
from rifttrace.metrics import score
from rifttrace.model import load_checkpoint_v4
from rifttrace.recovery import confidence, recover
from rifttrace.tracking import Cand, resolve_exclusive_ownership


class EngineTests(unittest.TestCase):
    def test_coordinate_orientation(self):
        self.assertEqual(px_to_norm(0, 260), (0.0, 0.0))
        self.assertEqual(px_to_norm(260, 0), (100.0, 100.0))

    def test_cut_breaks_recovery(self):
        xy = np.array([[[100.0, 200.0]], [[np.nan, np.nan]], [[180.0, 200.0]]])
        out, kind, _ = recover(xy, np.ones((3, 1)), np.array([0, 1, 2]))
        self.assertEqual(kind[1, 0], 2)
        self.assertEqual(out[1, 0, 0], 140.0)
        out, kind, _ = recover(xy, np.ones((3, 1)), np.array([0, 20, 40]))
        self.assertEqual(kind[1, 0], 0)
        self.assertTrue(np.isnan(out[1, 0]).all())

    def test_long_gap_remains_unknown(self):
        xy = np.full((130, 1, 2), np.nan)
        xy[0, 0] = [10, 50]
        xy[-1, 0] = [100, 200]
        _, kind, _ = recover(xy, np.ones((130, 1)), np.arange(130))
        self.assertEqual(kind[1, 0], 3)
        self.assertEqual(kind[64, 0], 0)

    def test_one_peak_one_owner_per_team(self):
        single = Cand(40, 20, 104, 208, 0.9, fused_logit=2)
        weak = Cand(40, 20, 104, 208, 0.4, fused_logit=-0.5)
        cands = [[[single]], [[weak]]] + [[[]] for _ in range(8)]
        states, _ = resolve_exclusive_ownership(
            [0], cands, [[0], [0]] + [[-1] for _ in range(8)], fps=10
        )
        self.assertEqual(states[:2], [[0], [-1]])

    def test_misses_and_wrong_identity(self):
        gt = np.array([[[0, 0], [1000, 0], [2000, 0]]])
        pred = np.array([[[450, 0], [np.nan, np.nan], [1000, 0]]])
        stats = score(pred, gt, [[True, True, True]])
        self.assertEqual(stats["coverage"], 1 / 3)
        self.assertEqual(stats["swap_rate"], 0.5)
        self.assertEqual(stats["returned"], 2)

    def test_export_timestamps_and_nulls(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "tracks.parquet"
            players = roster(Path("examples/roster.json"), Path(temp))
            export(
                path,
                players,
                1.25,
                11,
                [0, 10],
                np.ones((2, 10, 2)),
                np.ones((2, 10), dtype=int),
                np.ones((2, 10)),
                5,
            )
            data = pq.read_table(path)
            self.assertEqual(data["video_ms"].to_pylist(), [1250] * 10 + [1750] * 10 + [2250] * 10)
            self.assertEqual(data["x"].null_count, 10)
            self.assertEqual(data["source"][10].as_py(), "unavailable")

    def test_confidence_is_source_specific(self):
        p = confidence(np.arange(5), np.full(5, 0.65))
        self.assertEqual(p[0], 0)
        self.assertGreater(p[1], p[3])
        self.assertEqual(p[-1], 0)

    @torch.inference_mode()
    def test_checkpoint_cpu_forward(self):
        torch.set_num_threads(2)
        weights = Path(rifttrace.__file__).with_name("rifttrace.pt")
        model, _ = load_checkpoint_v4(weights)
        model.eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 987592)
        teams = torch.tensor([0] * 5 + [1] * 5)
        sp, ids = model.encode_prototypes(torch.zeros(10, 3, 32, 32), teams)
        runner = BatchedWorldModelRunner(
            model, True, torch.zeros(3, 256, 256), sp, ids, teams, torch.device("cpu")
        )
        result = runner.process_chunk(torch.zeros(2, 3, 3, 256, 256), [3, 4], update_bank=False)
        peaks = np.stack(
            [
                result[key].numpy()
                for key in (
                    "scores",
                    "reid_sim",
                    "reid_margin",
                    "fused_score",
                    "cx_px",
                    "cy_px",
                    "x_norm",
                    "y_norm",
                )
            ]
        )
        self.assertTrue(np.isfinite(peaks).all())
        self.assertEqual(track(peaks, [3, 4])[0].shape, (2, 10, 2))
