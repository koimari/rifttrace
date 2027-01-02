"""Local contact sheets for inspecting candidate replay boundaries."""

from pathlib import Path

import cv2
import numpy as np


def _samples(start, end, lo, hi):
    """Three interior samples plus context inside the requested scan window."""
    pad = min(0.1, (hi - lo) / 4)
    if lo > start:
        yield "Before", max(start, lo - 0.5)
    yield "Start", lo + pad
    yield "Middle", (lo + hi) / 2
    yield "End", hi - pad
    if hi < end:
        yield "After", hi + min(0.5, max(0.0, end - hi - 0.1))


def _fit(image, width, height):
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interpolation)


def _label(canvas, text, x, y, color=(235, 235, 235)):
    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)


def _sheet(cap, box, samples, lo, hi, second_box=None):
    # One row per sample keeps even a very wide scoreboard crop readable.
    boxes = [box] if second_box is None else [box, second_box]
    width = 530 + 430 * len(boxes)
    sheet = np.full((60 + 280 * len(samples), width, 3), (28, 24, 22), dtype=np.uint8)
    _label(sheet, f"Review   [{lo:.3f}, {hi:.3f}) s", 20, 37)
    _label(sheet, "Overlay crop", 530, 37)
    if second_box is not None:
        _label(sheet, "Second live crop", 960, 37)
    for row, (title, target) in enumerate(samples):
        if not cap.set(cv2.CAP_PROP_POS_MSEC, target * 1000):
            raise ValueError(f"Could not seek to {target:.3f} s for review.")
        ok, frame = cap.read()
        actual = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
        if not ok or frame is None or not np.isfinite(actual) or abs(actual - target) > 0.1:
            raise ValueError(f"Could not verify a review frame near {target:.3f} s.")
        top = 60 + 280 * row
        thumb = _fit(frame, 480, 270)
        sheet[top : top + len(thumb), 20 : 20 + thumb.shape[1]] = thumb
        _label(sheet, f"{title}   {actual:.3f} s", 530, top + 34, (153, 222, 166))
        for index, (x, y, w, h) in enumerate(boxes):
            if y + h > frame.shape[0] or x + w > frame.shape[1]:
                raise ValueError(f"Overlay crop falls outside the decoded frame at {actual:.3f} s.")
            crop = _fit(frame[y : y + h, x : x + w], 400, 192)
            left = 530 + index * 430
            sheet[top + 56 : top + 56 + len(crop), left : left + crop.shape[1]] = crop
    return sheet


def write_reviews(video, box, spans, folder, start, end, *, second_box=None):
    """Write one JPEG per candidate, using only the scanned video as the source."""
    if not spans:
        return
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(Path(video).resolve()))
    try:
        for index, (lo, hi) in enumerate(spans, 1):
            samples = list(_samples(start, end, lo, hi))
            sheet = _sheet(cap, box, samples, lo, hi, second_box)
            ok, encoded = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise ValueError(f"Could not encode review {index}.")
            with (folder / f"review-{index:04d}.jpg").open("xb") as output:
                output.write(encoded.tobytes())
    finally:
        cap.release()
