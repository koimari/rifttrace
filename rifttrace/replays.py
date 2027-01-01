"""Find likely repeats of a replay badge for human review before tracking."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .fast_decode import iter_minimap_batches, probe_video


def match(frames, examples):
    """Match fixed-location grayscale crops by normalized cross-correlation."""

    def normalize(images):
        pixels = images.astype(np.float32).reshape(len(images), -1)
        pixels -= pixels.mean(axis=1, keepdims=True)
        scale = pixels.std(axis=1, keepdims=True)
        return pixels / np.maximum(scale, 1), scale

    templates, contrast = normalize(examples)
    if (contrast < 15).any():
        raise ValueError("Low contrast in replay example. Check the time and crop.")
    pixels, scale = normalize(frames)
    similarity = (pixels @ templates.T) / pixels.shape[1]
    return (scale[:, 0] >= 15) & (similarity.max(axis=1) >= 0.85)


def intervals(flags):
    """Return half-open 10 Hz index ranges for sustained badge matches."""
    edges = np.flatnonzero(np.diff(np.r_[False, np.asarray(flags, dtype=bool), False]))
    spans = []
    for first, stop in edges.reshape(-1, 2).tolist():
        if stop - first < 5:
            continue
        if spans and first - spans[-1][1] <= 3:
            spans[-1] = spans[-1][0], stop
        else:
            spans.append((first, stop))
    return spans


def scan(video, box, times, start=0.0, end=None):
    """Find candidates in video seconds. Examples can be outside the scan window."""
    video = Path(video).resolve()
    info = probe_video(video)
    end = info.duration_s if end is None else end
    if not 0 <= start < end <= info.duration_s:
        raise ValueError("Check the scan window against the video duration.")
    if not times or not all(0 <= t < info.duration_s for t in times):
        raise ValueError("Choose an example time inside the video.")
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) < 8 or x + w > info.width or y + h > info.height:
        raise ValueError("Badge must fit inside the frame and measure at least 8 by 8 pixels.")
    roi = dict(x=x, y=y, w=w, h=h)

    def batches(lo, hi):
        for _, _, frames in iter_minimap_batches(
            video, roi, target_fps=10, start_s=lo, end_s=hi, out_size=32, threads=2
        ):
            yield np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])

    examples = []
    for t in times:
        sample = list(batches(t, min(t + 0.3, info.duration_s)))
        if not sample:
            raise ValueError(f"No frame decoded at {t} seconds. Choose another example.")
        examples.append(sample[0][0])
    templates = np.stack(examples)
    flags = []
    for frames in batches(start, end):
        flags.extend(match(frames, templates).tolist())
    if not flags or len(flags) < (end - start) * 10 - 2:
        raise RuntimeError("Video ended before the requested scan finished.")
    return [(start + a / 10, min(end, start + b / 10)) for a, b in intervals(flags)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "--at",
        type=float,
        action="append",
        required=True,
        help="Video second showing the badge. Repeat for other designs at the same location.",
    )
    parser.add_argument(
        "--roi",
        type=int,
        nargs=4,
        required=True,
        metavar=("X", "Y", "W", "H"),
        help="Rectangle around the badge in source pixels, measured from the top left.",
    )
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float)
    args = parser.parse_args(argv)
    try:
        spans = scan(args.video, args.roi, args.at, args.start, args.end)
    except ValueError as exc:
        parser.error(str(exc))
    if not spans:
        print("No sustained matches. Check the badge crop and example time.", file=sys.stderr)
        return
    print("Review each candidate and its boundaries before using these flags.", file=sys.stderr)
    print(" ".join(f"--exclude {round(lo, 3)} {round(hi, 3)}" for lo, hi in spans))


if __name__ == "__main__":
    main()
