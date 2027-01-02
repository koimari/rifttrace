"""Public VOD-only inference path. No match IDs, labels or alignment files."""

import argparse
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .auto_roi import compute_clean_median_bg, detect_minimap_roi
from .engine import _chunk_tensors_to_cands, extract_candidates
from .fast_decode import probe_video
from .model import load_checkpoint_v4
from .recovery import confidence, recover
from .refinement import refine_gaps
from .tracking import _finite_peaks, resolve_exclusive_ownership, viterbi_track_scaled


def roster(path, icons):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    names = []
    for team in ("blue", "red"):
        group = data.get(team)
        if not isinstance(group, list) or len(group) != 5:
            raise ValueError(f"Expected five champion IDs for {team}")
        for name in group:
            if not isinstance(name, str) or not re.fullmatch("[A-Za-z0-9]+", name):
                raise ValueError("Use Data Dragon champion IDs, e.g. LeeSin")
            names.append(name)
    if len(set(names)) != 10:
        raise ValueError("Expected ten different champions")
    return [
        dict(champion=c, participant_id=i + 1, icon=icons / (c + ".png"))
        for i, c in enumerate(names)
    ]


def track(peaks, fis):
    peaks = _finite_peaks(peaks)
    pred = _chunk_tensors_to_cands(*peaks, min_cand_conf=0.08)
    rows = [list(col) for col in zip(*pred)]
    states = [viterbi_track_scaled(k, fis, c, fps=10) for k, c in enumerate(rows)]
    states, _ = resolve_exclusive_ownership(fis, rows, states, fps=10)
    state = np.array(states).T
    i, k = np.where(state >= 0)
    xy = np.full((*state.shape, 2), np.nan)
    score = np.zeros(state.shape)
    # States index filtered candidates. A rejected peak can precede the winner.
    slots = np.fromiter(
        (pred[t][champ][choice].peak_index for t, champ, choice in zip(i, k, state[i, k])),
        dtype=np.intp, count=len(i),
    )
    xy[i, k] = peaks[6:8, i, k, slots].T * 148.7
    score[i, k] = peaks[3, i, k, slots]
    return xy, score


def export(path, players, start, n, fis, xy, kind, quality, stride):
    coords = np.full((n, 10, 2), np.nan, dtype=np.float32)
    coords[fis] = xy
    status = np.full((n, 10), 4, dtype=np.int8)
    status[fis] = kind
    scores = np.zeros((n, 10), dtype=np.float32)
    scores[fis] = quality
    values = coords[::stride].reshape(-1, 2)
    rows = len(values) // 10
    labels = np.array(["missing", "detected", "interpolated", "held", "unavailable"])
    data = pa.table(
        {
            "video_ms": np.repeat(round(start * 1000) + np.arange(rows) * 100 * stride, 10),
            "team": np.tile(["blue"] * 5 + ["red"] * 5, rows),
            "champion": np.tile([p["champion"] for p in players], rows),
            "x": pa.array(values[:, 0], from_pandas=True),
            "z": pa.array(values[:, 1], from_pandas=True),
            "confidence": confidence(status[::stride], scores[::stride]).ravel(),
            "score": scores[::stride].ravel(),
            "source": labels[status[::stride].ravel()],
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(data, path, compression="zstd")


def main():
    parser = argparse.ArgumentParser(description="Track ten champions from a spectator VOD.")
    parser.add_argument("video", type=Path)
    parser.add_argument("roster", type=Path)
    parser.add_argument("--icons", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--map", type=Path, help="Summoner's Rift map11.png for auto-detection")
    group.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"))
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float)
    parser.add_argument(
        "--exclude", type=float, nargs=2, metavar=("START", "END"), action="append", default=[],
        help="Mark a replay unavailable in absolute video seconds [START, END). Repeat as needed.",
    )
    parser.add_argument("--hz", type=int, choices=(2, 10), default=10)
    parser.add_argument(
        "--include-edges", action="store_true",
        help="Try the first and last three frames by repeating the center for missing context.",
    )
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument(
        "--estimate-gaps",
        action="store_true",
        help="Observer footage only. Allows offline interpolation.",
    )
    recovery.add_argument(
        "--refine-gaps",
        action="store_true",
        help="Experimental observer recovery with visual path refinement. Includes gap estimation.",
    )
    parser.add_argument(
        "--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    for lo, hi in args.exclude:
        if not 0 <= lo < hi < float("inf"):
            parser.error("--exclude requires finite video seconds with 0 <= START < END")
    t = time.perf_counter()
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    players = roster(args.roster, args.icons)
    for p in players:
        if not p["icon"].is_file():
            parser.error(f"Missing portrait: {p['icon']}")
    video = args.video.resolve(strict=True)
    info = probe_video(video)
    end = info.duration_s if args.end is None else args.end
    if not 0 <= args.start < end <= info.duration_s + 0.001:
        parser.error("Check the start and end times in video seconds")
    if args.out.suffix.lower() != ".parquet" or args.out.exists():
        parser.error("Choose a new .parquet output path")
    if args.roi:
        x, y, w, h = args.roi
        if min(x, y) < 0 or min(w, h) < 32 or x + w > info.width or y + h > info.height:
            parser.error("Crop must be within the video")
        roi = dict(x=x, y=y, w=w, h=h)
    else:
        roi = detect_minimap_roi(video, args.map, exclude=args.exclude)["inner_rift_roi"]
    print("Minimap", roi, flush=True)
    bg, _ = compute_clean_median_bg(video, roi, map11_path=args.map, exclude=args.exclude)
    device = torch.device(args.device)
    model, _ = load_checkpoint_v4(
        Path(__file__).with_name("rifttrace.pt"), device, use_fp16=device.type == "cuda"
    )
    model.eval()
    peaks, fis, n, *_ = extract_candidates(
        model, True, device, video, players, roi, args.start, end, bg, exclude=args.exclude,
        include_edges=args.include_edges,
    )
    xy, score = track(peaks, fis)
    kind = np.isfinite(xy[..., 0]).astype(np.uint8)
    if n < int((end - args.start) * 10) - 2:
        raise RuntimeError("Decoder stopped before the requested end of the recording")
    if args.estimate_gaps or args.refine_gaps:
        xy, kind, score = recover(xy, score, np.asarray(fis))
        if args.refine_gaps:
            xy = refine_gaps(xy, kind, score, peaks, fis)
    export(args.out, players, args.start, n, fis, xy, kind, score, 10 // args.hz)
    print(
        json.dumps(
            dict(
                frames=n,
                accepted=len(fis),
                seconds=round(time.perf_counter() - t, 2),
                peak_cuda_mb=round(torch.cuda.max_memory_allocated() / 1e6, 2)
                if device.type == "cuda"
                else None,
            )
        )
    )


if __name__ == "__main__":
    main()
