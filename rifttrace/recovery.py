"""Offline smoothing and conservative gap recovery for observer recordings."""

import numpy as np


def reject_islands(xy, frames, length=12):
    # Discard brief detections separated from both neighboring tracks by jumps.
    clean = xy.copy()
    for k in range(xy.shape[1]):
        idx = np.flatnonzero(np.isfinite(xy[:, k, 0]))
        if len(idx) < 3:
            continue
        p = xy[idx, k]
        distance = np.linalg.norm(np.diff(p, axis=0), axis=-1)
        dt = np.diff(frames[idx])
        cut = dt > np.diff(idx)
        jump = (distance > (180 + dt * 70)) | cut
        starts = np.r_[0, np.flatnonzero(jump) + 1]
        stops = np.r_[starts[1:], len(idx)]
        lengths = stops - starts
        bad = (lengths <= length) & (starts > 0) & (stops < len(idx))
        # Tracks touching a cut have no context on the other side.
        bad &= ~np.r_[False, cut[jump]] & ~np.r_[cut[jump], False]
        clean[idx[np.repeat(bad, lengths)], k] = np.nan
    return clean


def _recover(xy, scores, frames, max_gap=100, edge=14):
    """Input shape (live frames, champions, 2). Do not bridge discarded frames."""
    xy = reject_islands(xy, frames)
    out = xy.copy()
    kinds = np.where(np.isfinite(xy[..., 0]), 1, 0).astype("uint8")
    quality = np.where(kinds > 0, scores, 0)
    segments = np.cumsum(np.r_[True, np.diff(frames) != 1])
    idx = np.arange(len(xy))
    for k in range(xy.shape[1]):
        p = xy[:, k]
        good = np.isfinite(p[:, 0])
        left = np.maximum.accumulate(np.where(good, idx, -len(idx)))
        right = np.minimum.accumulate(np.where(good, idx, 2 * len(idx))[::-1])[::-1]
        a, b = left.clip(0), right.clip(max=len(idx) - 1)
        dl = np.where((segments[a] == segments) & (left >= 0), idx - a, 100000)
        dr = np.where((segments[b] == segments) & (right < len(idx)), b - idx, 100000)
        gap = dl + dr
        dist = np.linalg.norm(p[a] - p[b], axis=-1)
        bridge = (~good) & (gap <= max_gap) & (dist <= 200 + gap * 70)
        frac = dl[bridge, None] / gap[bridge, None]
        out[bridge, k] = p[a[bridge]] * (1 - frac) + p[b[bridge]] * frac
        kinds[bridge, k] = 2
        quality[bridge, k] = np.minimum(scores[a[bridge], k], scores[b[bridge], k]) * np.exp(
            -gap[bridge] / 40
        )
        hold = (~good) & (~bridge) & (np.minimum(dl, dr) <= edge)
        nearest = np.where(dl < dr, a, b)[hold]
        out[hold, k] = p[nearest]
        kinds[hold, k] = 3
        quality[hold, k] = scores[nearest, k] * np.exp(-np.minimum(dl, dr)[hold] / 8)
    return out, kinds, quality


def recover(xy, scores, frames, threshold=0.48):
    base, kind, q = _recover(xy, scores, frames)
    trusted = xy.copy()
    trusted[scores < threshold] = np.nan
    alt, ak, aq = _recover(trusted, scores, frames)
    use = (ak == 2) & ((kind != 1) | (q < threshold))
    base[use], kind[use], q[use] = alt[use], ak[use], aq[use]
    return base, kind, q


def confidence(kind, score):
    """Coarse reliability estimates for the 450-unit criterion, not raw neural logits."""
    p = np.zeros_like(score, dtype=np.float32)
    for source, edges, levels in [
        (1, [0.4, 0.5], [0.55, 0.90, 0.99]),
        (2, [0.1, 0.2, 0.3, 0.4], [0.60, 0.70, 0.85, 0.95, 0.98]),
        (3, [0.3, 0.4], [0.35, 0.50, 0.60]),
    ]:
        mask = kind == source
        p[mask] = np.take(levels, np.digitize(score[mask], edges))
    return p
