"""Locate repeated replay badges or gaps in a live overlay for review before tracking."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from .fast_decode import iter_minimap_batches, probe_video
from .review import write_reviews


class OverlayMatcher:
    """Compare grayscale crops against fixed examples from one overlay location.

    Supply one or more examples as an (N, height, width) array on a 0–255
    intensity scale. Each call is independent. No waiting for later frames
    or joining adjacent intervals.
    """

    def __init__(self, examples: np.ndarray):
        examples = np.asarray(examples)
        if examples.ndim != 3 or not all(examples.shape):
            raise ValueError("Expected at least one grayscale crop with shape (N, H, W).")
        self._shape = examples.shape[1:]
        self._templates, contrast = self._normalize(examples)
        if (contrast < 15).any():
            raise ValueError("Low contrast in overlay example. Check the time and crop.")

    @staticmethod
    def _normalize(images):
        pixels = images.astype(np.float32).reshape(len(images), -1)
        if not np.isfinite(pixels).all():
            raise ValueError("Overlay crops must contain finite pixel values.")
        pixels -= pixels.mean(axis=1, keepdims=True)
        scale = pixels.std(axis=1, keepdims=True)
        return pixels / np.maximum(scale, 1), scale

    def match(self, frames: np.ndarray) -> np.ndarray:
        """Return a Boolean per crop, true if any example matches."""
        frames = np.asarray(frames)
        if frames.ndim != 3 or frames.shape[1:] != self._shape:
            raise ValueError(f"Expected a batch of grayscale crops of shape {self._shape}.")
        if len(frames) == 0:
            return np.empty(0, dtype=bool)
        pixels, scale = self._normalize(frames)
        similarity = (pixels @ self._templates.T) / pixels.shape[1]
        return (scale[:, 0] >= 15) & (similarity.max(axis=1) >= 0.85)

    def matches(self, frame: np.ndarray) -> bool:
        """Check a single grayscale crop of shape (height, width)."""
        return bool(self.match(np.asarray(frame)[None])[0])


def match(frames, examples):
    """Match fixed-location grayscale crops by normalized cross-correlation."""
    return OverlayMatcher(examples).match(frames)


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


def scan(
    video, box, times, start=0.0, end=None, *, example_video=None, missing=False,
    second_live_box=None,
):
    """Find intervals in video. Read times from example_video if supplied.

    Both recordings use the same overlay rectangle in source pixels.
    The scan window and returned intervals always refer to video.
    With missing=True, find sustained absences of all supplied live examples.
    If second_live_box is given, either region can confirm the live overlay.
    """
    if second_live_box is not None and not missing:
        raise ValueError("A second live region requires missing=True.")
    video = Path(video).resolve()
    info = probe_video(video)
    source = video if example_video is None else Path(example_video).resolve()
    example = info if source == video else probe_video(source)
    end = info.duration_s if end is None else end
    if not 0 <= start < end <= info.duration_s:
        raise ValueError("Check the scan window against the video duration.")
    if not times or not all(0 <= t < example.duration_s for t in times):
        raise ValueError("Choose a time inside the example recording.")
    boxes = [box] if second_live_box is None else [box, second_live_box]
    for x, y, w, h in boxes:
        if min(x, y) < 0 or min(w, h) < 8 or any(
            x + w > frame.width or y + h > frame.height for frame in (info, example)
        ):
            raise ValueError(
                "Badge or live overlay must fit in each frame and measure at least 8 by 8 pixels."
            )

    def batches(path, roi, lo, hi):
        for _, _, frames in iter_minimap_batches(
            path, roi, target_fps=10, start_s=lo, end_s=hi, out_size=32, threads=2
        ):
            yield np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames])

    # Validate all templates before decoding the long scan window.
    regions = []
    for x, y, w, h in boxes:
        roi = dict(x=x, y=y, w=w, h=h)
        examples = []
        for t in times:
            sample = list(batches(source, roi, t, min(t + 0.3, example.duration_s)))
            if not sample:
                raise ValueError(f"No frame decoded at {t} seconds. Choose another example.")
            examples.append(sample[0][0])
        regions.append((roi, OverlayMatcher(np.stack(examples))))

    # The decoder samples each region on the same 10 Hz clock. Combine raw
    # matches before joining short gaps, independent of batch boundaries.
    visible = None
    for roi, matcher in regions:
        parts = [matcher.match(frames) for frames in batches(video, roi, start, end)]
        if not parts or sum(map(len, parts)) < (end - start) * 10 - 2:
            raise RuntimeError("Video ended before the requested scan finished.")
        matches = np.concatenate(parts)
        if visible is None:
            visible = matches
        elif len(matches) != len(visible):
            raise RuntimeError("Overlay scans differ in length. Check the recording and scan window.")
        else:
            visible |= matches
    flags = ~visible if missing else visible
    # Match the tracker's millisecond clock. Adding fractional seconds can
    # shift both ends of a half-open exclusion by one sample after JSON export.
    start_ms = round(start * 1000)
    return [
        ((start_ms + a * 100) / 1000, min(end, (start_ms + b * 100) / 1000))
        for a, b in intervals(flags)
    ]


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
    parser.add_argument(
        "--second-live-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
        help="With --live-at, check another symbol at the same times. "
             "Report a gap only when both symbols disappear.",
    )
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--end", type=float)
    parser.add_argument(
        "--json", action="store_true",
        help="Print intervals for review as JSON with start and end in video seconds.",
    )
    parser.add_argument(
        "--review-dir", type=Path,
        help="Save a local JPEG with full frames and overlay crops for each candidate. "
             "Choose a new directory.",
    )
    args = parser.parse_args(argv)
    if args.second_live_roi is not None and args.live_at is None:
        parser.error("--second-live-roi requires --live-at.")
    if args.review_dir is not None and args.review_dir.exists():
        parser.error("Choose a new directory for --review-dir.")
    try:
        spans = scan(
            args.video, args.roi, args.at or args.live_at, args.start, args.end,
            example_video=args.example_video, missing=args.live_at is not None,
            second_live_box=args.second_live_roi,
        )
        if args.review_dir is not None and spans:
            end = args.end if args.end is not None else probe_video(args.video).duration_s
            options = {"second_box": args.second_live_roi} if args.second_live_roi else {}
            write_reviews(args.video, args.roi, spans, args.review_dir, args.start, end, **options)
            print(f"Review images saved in {args.review_dir}", file=sys.stderr)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.json:
        report = {
            "kind": "live_overlay_gap" if args.live_at is not None else "badge_match",
            "review_required": True,
            "roi_xywh": args.roi,
            "intervals": [{"start_s": lo, "end_s": hi} for lo, hi in spans],
        }
        if args.second_live_roi:
            report["second_live_roi_xywh"] = args.second_live_roi
        print(json.dumps(report, indent=2, allow_nan=False))
        return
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
