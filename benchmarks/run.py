"""CPU benchmark for the public RiftTrace engine. No footage or downloads."""

import hashlib
import inspect
import json
import platform
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import torch

# Run from the working tree or from a pinned snapshot in a temporary directory.
sys.path.insert(0, str(Path.cwd()))
from rifttrace import __main__ as cli  # noqa: E402
from rifttrace import engine, portraits  # noqa: E402

DEVICE = torch.device("cpu")
WEIGHTS = Path(engine.__file__).with_name("rifttrace.pt")


def fixture(seed, directory):
    """Four five-on-five crossings, one per seed. All artwork is generated."""
    rng = np.random.default_rng(seed)
    bg = cv2.resize(rng.integers(12, 90, (26, 26, 3), dtype=np.uint8), (260, 260))
    frames = np.tile(bg, (120, 1, 1, 1))
    players = []
    sprites = []
    for k in range(10):
        icon = cv2.resize(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8), (48, 48))
        file = directory / f"{k}.png"
        if not cv2.imwrite(str(file), icon):
            raise OSError(file)
        players.append(dict(participant_id=k + 1, champion=str(k), icon=file))
        sprite, alpha, _ = portraits.render_champion_patch(icon, team=k // 5)
        sprites.append((sprite, alpha[:, :, None]))

    # Separate lanes converge near the middle, then fan out. No time warp.
    t = np.linspace(-1, 1, len(frames))[:, None]
    lane = np.tile(np.arange(-2, 3), 2)
    sign = np.repeat([1, -1], 5)
    x = 130 + 63 * t * sign + rng.uniform(-12, 12, 10)
    y = 130 + lane * (10 + 30 * abs(t)) + rng.uniform(-7, 7, 10)
    centers = np.rint(np.stack([x, y], -1)).astype(int)
    order = rng.permutation(10)
    for frame, positions in zip(frames, centers):
        for k in order:
            sprite, alpha = sprites[k]
            i, j = positions[k] - len(sprite) // 2
            crop = frame[j : j + len(sprite), i : i + len(sprite)]
            crop[:] = crop * (1 - alpha) + sprite * alpha
    truth = (centers * [1, -1] + [0, 260]) * (14870 / 260)
    return bg, players, frames, truth


def crossing(model, directory, seed):
    bg, players, frames, truth = fixture(seed, directory)
    options = {}
    if "include_edges" in inspect.signature(engine.extract_candidates).parameters:
        options["include_edges"] = True
    batches = [(range(i, i + 12), None, frames[i : i + 12]) for i in range(0, 120, 12)]
    with (
        patch.object(engine, "iter_minimap_batches", return_value=iter(batches)),
        patch.object(engine, "_calibrate_gate") as gate,
    ):
        gate.return_value.is_live_batch.side_effect = lambda images: np.ones(len(images), bool)
        peaks, ids, count, *_ = engine.extract_candidates(
            model, True, DEVICE, None, players, {}, 0, 12, bg, **options
        )
    margin = 0 if options.get("include_edges") else 3
    assert count == len(truth) and ids == list(range(margin, count - margin))
    xy, scores = cli.track(peaks, ids)
    coords, kind, quality = cli.recover(xy, scores, np.asarray(ids))
    if hasattr(cli, "refine_gaps"):
        coords = cli.refine_gaps(coords, kind, quality, peaks, ids)
    predicted = np.full_like(truth, np.nan)
    predicted[ids] = coords.astype(np.float32)
    good = np.linalg.norm(predicted - truth, axis=-1) <= 450
    confidence = np.zeros(good.shape)
    confidence[ids] = cli.confidence(kind, quality.astype(np.float32))
    valid = np.isfinite(predicted).all(-1)
    loss = -np.log(np.where(good, confidence, 1 - confidence).clip(min=1e-12))
    return dict(
        correct=int(good.sum()),
        eligible=good.size,
        returned=int(valid.sum()),
        middle_correct=int(good[45:75].sum()),
        middle_eligible=good[45:75].size,
        middle_returned=int(valid[45:75].sum()),
        middle_loss_sum=float(loss[45:75][valid[45:75]].sum()),
        return_loss_sum=float(loss[valid].sum()),
    )


def turns():
    """Test recovery in isolation. The weak peaks are noisy and sometimes absent."""
    rng = np.random.default_rng(420)
    hits = total = 0
    for length in (20, 30, 40, 50):
        for _ in range(24):
            ids = np.arange(length + 2)
            angle = rng.uniform(-np.pi, np.pi)
            speed = rng.uniform(30, 55)
            step = speed * np.array([np.cos(angle), np.sin(angle)])
            target = 7400 + np.minimum(ids, ids[::-1])[:, None] * step
            xy = target[:, None].copy()
            xy[1:-1] = np.nan
            peaks = np.zeros((8, len(ids), 1, 4), np.float32)
            peaks[0, :, 0, 0] = rng.choice([0, 0.2], len(ids), p=[0.1, 0.9])
            peaks[3, :, 0, 0] = 0.25
            peaks[6:8, :, 0, 0] = (target + rng.normal(0, 45, target.shape)).T / 148.7
            out, kind, score = cli.recover(xy, np.ones(xy.shape[:2]), ids)
            if hasattr(cli, "refine_gaps"):
                out = cli.refine_gaps(out, kind, score, peaks, ids)
            hits += int((np.linalg.norm(out[1:-1, 0] - target[1:-1], axis=1) <= 450).sum())
            total += length
    return dict(correct=hits, eligible=total)


def overlapping_crops(model):
    """Compare shared and independent crop scoring on the same forced peak."""
    generator = torch.Generator().manual_seed(9)
    teams = torch.tensor([0] * 5 + [1] * 5)
    spatial, identity = model.encode_prototypes(
        torch.rand(10, 3, 32, 32, generator=generator), teams
    )
    bg = torch.zeros(1, 3, 256, 256)

    def peak(heatmap, kernel):
        result = torch.zeros_like(heatmap)
        result[:, :, 20, 20] = 0.9
        return result

    def run(clips, share):
        runner = engine.BatchedWorldModelRunner(
            model, True, bg, spatial, identity, teams, DEVICE, dedup_crops=share
        )
        return runner.process_chunk(clips, list(range(len(clips))), update_bank=False)

    hits = count = 0
    with patch.object(engine, "_nms_2d", peak):
        for _ in range(4):
            clips = torch.rand(8, 3, 3, 256, 256, generator=generator)
            shared, separate = run(clips, True), run(clips, False)
            assert int(separate["crop_count"]) == len(clips) * 10
            match = torch.ones((len(clips), 10), dtype=torch.bool)
            for key in ("reid_sim", "reid_margin", "fused_score"):
                match &= torch.isclose(
                    shared[key][:, :, 0], separate[key][:, :, 0], atol=1e-5, rtol=1e-5
                )
            hits += int(match.sum())
            count += match.numel()
    return dict(correct=hits, eligible=count)


def cut_boundaries(model):
    """Trace both detector neighbors at every live center within 300 ms of a cut."""
    ids = np.arange(200)
    live = np.ones(len(ids), bool)
    for i, start in enumerate(range(10, 190, 15)):
        live[start : start + 1 + i % 2] = False
    frames = np.broadcast_to(ids.astype(np.uint8)[:, None, None, None], (200, 32, 32, 3)).copy()
    players = [dict(participant_id=i + 1) for i in range(10)]
    batches = [(ids[i : i + 20], None, frames[i : i + 20]) for i in range(0, 200, 20)]
    samples = {}

    def observe(clips, centers, **kwargs):
        intensity = (clips[:, :, 0, 0, 0] * 255).round().int().tolist()
        samples.update(zip(centers, intensity))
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
        return {"crop_count": 0, **{k: torch.zeros(len(centers), 10, 4) for k in keys}}

    with (
        patch.object(engine, "iter_minimap_batches", return_value=iter(batches)),
        patch.object(engine, "build_proto_icons", return_value=np.zeros((10, 3, 32, 32))),
        patch.object(engine, "_calibrate_gate") as gate,
        patch.object(engine, "BatchedWorldModelRunner") as runner,
    ):
        gate.return_value.is_live_batch.side_effect = lambda a: live[a[:, 0, 0, 0]]
        runner.return_value.process_chunk.side_effect = observe
        engine.extract_candidates(
            model,
            True,
            DEVICE,
            None,
            players,
            {},
            0,
            20,
            np.zeros((260, 260, 3), dtype=np.uint8),
            use_bank=False,
        )
    hits = total = 0
    for i in ids[3:-3]:
        if not live[i] or live[i - 3 : i + 4].all():
            continue
        before = i - 3 if live[i - 3 : i].all() else i
        after = i + 3 if live[i + 1 : i + 4].all() else i
        hits += int(samples.get(i) == [before, i, after])
        total += 1
    return dict(correct=hits, eligible=total)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    model, _ = cli.load_checkpoint_v4(WEIGHTS, DEVICE, use_fp16=False)
    model.eval()
    with TemporaryDirectory() as temp:
        recordings = [crossing(model, Path(temp), seed) for seed in (11, 22, 33, 44)]
    print(
        json.dumps(
            dict(
                checkpoint=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
                environment=dict(
                    python=platform.python_version(),
                    numpy=np.__version__,
                    torch=torch.__version__,
                    opencv=cv2.__version__,
                ),
                crossings=recordings,
                turns=turns(),
                crops=overlapping_crops(model),
                cuts=cut_boundaries(model),
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
