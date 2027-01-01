"""Locate repeated replay badges or gaps in a live overlay for review before tracking."""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

from .fast_decode import iter_minimap_batches, probe_video
from .review import write_reviews


def match(frames, examples):
    """Match fixed-location grayscale crops by normalized cross-correlation."""

    def normalize(images):
        pixels = images.astype(np.float32).reshape(len(images), -1)
        pixels -= pixels.mean(axis=1, keepdims=True)
        scale = pixels.std(axis=1, keepdims=True)
        return pixels / np.maximum(scale, 1), scale

    templates, contrast = normalize(examples)
    if (contrast < 15).any():
        raise ValueError("Low contrast in overlay example. Check the time and crop.")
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


def scan(video, box, times, start=0.0, end=None, *, example_video=None, missing=False):
    """Find intervals in video. Read times from example_video if supplied.

    Both recordings use the same overlay rectangle in source pixels.
    The scan window and returned intervals always refer to video.
    With missing=True, find sustained absences of all supplied live examples.
    """
    video = Path(video).resolve()
    info = probe_video(video)
    source = video if example_video is None else Path(example_video).resolve()
    example = info if source == video else probe_video(source)
    end = info.duration_s if end is None else end
    if not 0 <= start < end <= info.duration_s:
        raise ValueError("Check the scan window against the video duration.")
    if not times or not all(0 <= t < example.duration_s for t in times):
        raise ValueError("Choose a time inside the example recording.")
    x, y, w, h = box
    if min(x, y) < 0 or min(w, h) < 8 or any(
        x + w > frame.width or y + h > frame.height for frame in (info, example)
    ):
        raise ValueError("Badge or live overlay must fit in each frame and measure at least 8 by 8 pixels.")
    roi = dict(x=x, y=y, w=w, h=h)

    def batches(path, lo, hi):
        for _, _, frames in iter_minimap_batches(
            path, roi, target_fps=10, start_s=lo, end_s=hi, out_size=32, threads=2
        ):
            yield np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])

    examples = []
    for t in times:
        sample = list(batches(source, t, min(t + 0.3, example.duration_s)))
        if not sample:
            raise ValueError(f"No frame decoded at {t} seconds. Choose another example.")
        examples.append(sample[0][0])
    templates = np.stack(examples)
    flags = []
    for frames in batches(video, start, end):
        matches = match(frames, templates)
        flags.extend((~matches if missing else matches).tolist())
    if not flags or len(flags) < (end - start) * 10 - 2:
        raise RuntimeError("Video ended before the requested scan finished.")
    return [(start + a / 10, min(end, start + b / 10)) for a, b in intervals(flags)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument(
        "--example-video", type=Path,
        help="Read all examples from another recording with the same overlay layout.",
    )
    examples = parser.add_mutually_exclusive_group(required=True)
    examples.add_argument(
        "--at",
        type=float,
        action="append",
        help="Badge time in seconds in the example recording or, by default, the video "
             "being scanned. Repeat for other designs at the same location.",
    )
    examples.add_argument(
        "--live-at",
        type=float,
        action="append",
        help="Time in seconds showing a fixed live overlay. Repeat for other live designs. "
             "List intervals where none match, for manual review only.",
    )
    parser.add_argument(
        "--roi",
        type=int,
        nargs=4,
        required=True,
        metavar=("X", "Y", "W", "H"),
        help="Rectangle around the overlay in source pixels, measured from the top left.",
    )
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float)
    parser.add_argument(
        "--review-dir", type=Path,
        help="Save a local JPEG with full frames and overlay crops for each candidate. "
             "Choose a new directory.",
    )
    args = parser.parse_args(argv)
    if args.review_dir is not None and args.review_dir.exists():
        parser.error("Choose a new directory for --review-dir.")
    try:
        spans = scan(
            args.video, args.roi, args.at or args.live_at, args.start, args.end,
            example_video=args.example_video, missing=args.live_at is not None,
        )
        if args.review_dir is not None and spans:
            end = args.end if args.end is not None else probe_video(args.video).duration_s
            write_reviews(args.video, args.roi, spans, args.review_dir, args.start, end)
            print(f"Review images saved in {args.review_dir}", file=sys.stderr)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.live_at is not None:
        if not spans:
            print("No sustained gaps in the live overlay.", file=sys.stderr)
            return
        print("Review live overlay gaps (start and end in video seconds).", file=sys.stderr)
        for lo, hi in spans:
            print(round(lo, 3), round(hi, 3))
        return
    if not spans:
        print("No sustained matches. Check the badge crop and example time.", file=sys.stderr)
        return
    print("Review each candidate and its boundaries before using these flags.", file=sys.stderr)
    print(" ".join(f"--exclude {round(lo, 3)} {round(hi, 3)}" for lo, hi in spans))


if __name__ == "__main__":
    main()
