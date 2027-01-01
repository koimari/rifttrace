"""A shared image location can represent different team-conditioned queries."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import rifttrace
from rifttrace.engine import BatchedWorldModelRunner
from rifttrace.model import LiveSpriteBank, load_checkpoint_v4


def overlapping_peaks(heatmap, kernel):
    peaks = torch.zeros_like(heatmap)
    peaks[:, :, 20, 20] = 0.9
    return peaks


class CropIdentityTests(unittest.TestCase):
    @torch.inference_mode()
    def test_shared_cell_matches_separate_crops_on_both_teams(self):
        torch.set_num_threads(2)
        device = torch.device("cpu")
        weights = Path(rifttrace.__file__).with_name("rifttrace.pt")
        model, _ = load_checkpoint_v4(weights, device, use_fp16=False)
        model.eval()
        teams = torch.tensor([0] * 5 + [1] * 5)
        rng = torch.Generator().manual_seed(9)
        icons = torch.rand(10, 3, 32, 32, generator=rng)
        spatial, identity = model.encode_prototypes(icons, teams)
        frames = torch.rand(2, 3, 3, 256, 256, generator=rng)
        bg = torch.zeros(1, 3, 256, 256)

        def batched(dedup):
            runner = BatchedWorldModelRunner(
                model, True, bg, spatial, identity, teams, device,
                sprite_bank=LiveSpriteBank(identity, teams), dedup_crops=dedup,
            )
            return runner.process_chunk(frames, [3, 4])

        def direct(dedup):
            return model.detect_clips_fast(
                frames, bg, spatial, identity, teams, dedup_crops=dedup
            )

        for module, run in (("engine", batched), ("model", direct)):
            with self.subTest(module=module), patch(
                f"rifttrace.{module}._nms_2d", overlapping_peaks
            ):
                separate = run(False)
                shared = run(True)
                for key in ("reid_sim", "reid_margin", "fused_score"):
                    torch.testing.assert_close(shared[key], separate[key], atol=1e-5, rtol=1e-5)
                self.assertEqual(int(separate["crop_count"]), 20)
                self.assertEqual(int(shared["crop_count"]), 4)
