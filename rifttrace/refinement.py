"""Offline visual refinement of already interpolated positions at 10 Hz.

The tracker emits four peaks per champion per frame. The weak peaks can still
carry motion information during an overlap. First borrow short, persistent
runs of evidence, then search for a consistent route between detections.
All adjustments stop at cuts and preserve source and confidence fields.
"""

import numpy as np

from .recovery import confidence
from .tracking import _finite_peaks

_DETECTED = 1
_INTERPOLATED = 2
_RAW = 0
_MARGIN = 2
_FUSED = 3
_UNITS_PER_PERCENT = 148.7
_MIN_RAW = 0.04
_RESERVED_RADIUS = 240
_CONFLICT_RADIUS = 200


def refine_gaps(xy, kind, scores, peaks, frames):
    """Refine recover() results on contiguous runs of accepted video frames.

    Coordinates have shape [frame, champion, 2]. The engine peak array has
    shape [feature, frame, champion, candidate]. Frame indices are on the
    original video grid. Missing rows and direct observations stay intact.
    """
    frames = np.asarray(frames, dtype=np.int64)
    if frames.ndim != 1 or len(frames) != len(xy) or (np.diff(frames) <= 0).any():
        raise ValueError("Expected one strictly increasing frame index per row")
    if xy.shape != (*kind.shape, 2) or scores.shape != kind.shape or kind.ndim != 2:
        raise ValueError("Expected matching position, source and score arrays")
    if peaks.ndim != 4 or peaks.shape[:3] != (8, *kind.shape) or not peaks.shape[-1]:
        raise ValueError("Peak array must align with recovered tracks")
    result = xy.copy()
    cuts = np.flatnonzero(np.diff(frames) != 1) + 1
    for start, stop in zip(np.r_[0, cuts], np.r_[cuts, len(frames)]):
        if stop - start < 5:
            continue
        segment = slice(start, stop)
        src = kind[segment]
        if not (src == _INTERPOLATED).any():
            continue
        # Use the precision of exported coordinates and reliability bands.
        coords = xy[segment].astype(np.float32)
        trust = confidence(src, scores[segment].astype(np.float32))
        raw = _finite_peaks(peaks[:, segment])
        points = np.moveaxis(raw[6:8], 0, -1) * _UNITS_PER_PERCENT
        curve = _curve(coords, src, trust)
        corrected = _supported(curve, src, raw, points)
        fallback = _bridge(curve, corrected, src)
        evidence = _rank(curve, src, raw, points)
        refined = _route(fallback, src, points, evidence)
        mask = src == _INTERPOLATED
        result[segment][mask] = np.clip(refined[mask], 0, 14870)
    return result


def _limit(x, bound):
    return x * np.minimum(1, bound / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True)))


def _curve(xy, src, trust):
    """Use up to 0.6 s of consecutive, trusted detections outside each gap.

    Cap speed at 500 units/s, ease velocities toward the chord for longer
    gaps and bound deviations. Keep original coordinates for uncertain edges.
    """
    out = xy.copy()
    for j in range(src.shape[1]):
        runs = np.flatnonzero(np.diff(np.r_[False, src[:, j] == _INTERPOLATED, False]))
        a, b = runs[::2] - 1, runs[1::2]
        valid = (a >= 0) & (b < len(src))
        a, b = a[valid], b[valid]
        p = xy[:, j]
        trusted = (src[:, j] == _DETECTED) & (trust[:, j] >= 0.90)
        valid = trusted[a] & trusted[b]
        a, b = a[valid], b[valid]
        if len(a) == 0:
            continue
        width = b - a
        chord = (p[b] - p[a]) / width[:, None]

        def velocity(frame, direction):
            indices = frame[:, None] + direction * np.arange(1, 7)
            safe = indices.clip(0, len(src) - 1)
            ok = (safe == indices) & trusted[safe]
            steps = np.diff(np.c_[frame, safe], axis=1)
            moves = p[safe] - p[safe - steps]
            ok &= np.linalg.norm(moves, axis=-1) < 155
            span = np.cumprod(ok, axis=1).sum(1)
            delta = p[frame + direction * span] - p[frame]
            v = _limit(direction * delta / np.maximum(1, span[:, None]), 50)
            return (v - chord) * (span[:, None] / 6) * (span[:, None] >= 3)

        vl, vr = velocity(a, -1), velocity(b, 1)
        n = width - 1
        k = np.repeat(np.arange(len(a)), n)
        f = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + 1
        idx = a[k] + f
        t = (f / width[k])[:, None]
        linear = p[a[k]] + f[:, None] * chord[k]
        # Multiple internal anchor sets can produce one continuous export run.
        # Only apply the cubic correction to spans that really were straight.
        err = np.linalg.norm(linear - p[idx], axis=1)
        bad = np.bincount(k, weights=err > 1, minlength=len(a)) > 0
        bad |= np.linalg.norm(chord, axis=1) > 65
        horizon = np.minimum(width[k, None], 30)
        delta = horizon * t * (1 - t) * ((1 - t) * vl[k] - t * vr[k])
        out[idx, j] += _limit(delta, 300) * ~bad[k, None]
    return out


def _supported(curve, src, peaks, points):
    """Use a nearby candidate only when it persists across five consecutive frames."""
    f, k = np.where(src == _INTERPOLATED)
    valid_frame = (f >= 2) & (f + 2 < len(src))
    f, k = f[valid_frame], k[valid_frame]
    pos = points[f, k]
    conf, score = peaks[_RAW, f, k], peaks[_FUSED, f, k]
    offset = pos - curve[f, k, None]
    distance = np.linalg.norm(offset, axis=-1)
    valid = (conf >= _MIN_RAW) & (distance < 1300)
    # A quick turn can move the icon by several pixels. Permit extra jitter
    # around the center peak but require support on both sides, without a cut.
    support = np.zeros_like(conf)
    for shift in (-2, -1, 1, 2):
        delta = np.linalg.norm(pos[:, :, None] - points[f + shift, k, None], axis=-1)
        near = delta < 100 + 85 * abs(shift)
        nearby = np.where(near, peaks[_RAW, f + shift, k, None], 0).max(2)
        valid &= nearby >= _MIN_RAW
        support += np.minimum(nearby, 0.5) / 4
    direct = np.where((src[f] == _DETECTED)[:, :, None], curve[f], np.inf)
    claimed = (np.linalg.norm(pos[:, :, None] - direct[:, None], axis=-1) < _RESERVED_RADIUS).any(2)
    rank = (score + support) * np.exp(-0.5 * (distance / 750) ** 2)
    keep = valid & ~claimed
    r = np.where(keep, rank, -np.inf)
    rows = np.flatnonzero(keep.any(1))
    best = r[rows].argmax(1)
    move = np.zeros_like(curve)
    weight = np.zeros(src.shape)
    # Reserve each weak visual candidate for the highest scoring track.
    # A competing interpolated player keeps its previous estimate.
    chosen = np.full(curve.shape, np.inf, dtype=np.float32)
    for row, b in sorted(zip(rows, best), key=lambda pair: -r[pair]):
        frame, champ = f[row], k[row]
        point = curve[frame, champ] + offset[row, b]
        if np.any(np.sum((point - chosen[frame]) ** 2, axis=-1) < _CONFLICT_RADIUS**2):
            continue
        chosen[frame, champ] = point
        weight[frame, champ] = np.clip(1.3 * r[row, b], 0.12, 0.9)
        move[frame, champ] = offset[row, b] * weight[frame, champ]
    # Smooth only supported corrections. Avoid spreading them into missing
    # frames, across cuts or onto observed anchors.
    out = curve.copy()
    for dt, scale in [(-1, 0.25), (0, 0.5), (1, 0.25)]:
        out[f, k] += np.where((weight[f, k] > 0)[:, None], scale * move[f + dt, k], 0)
    return out


def _bridge(curve, corrected, src, radius=15):
    """Interpolate the residual. Stop at non-gap rows, fading to zero within 1.5s."""
    active = src == _INTERPOLATED
    delta = np.where(active[..., None], corrected - curve, 0.0)
    anchor = ~active | np.any(delta != 0, axis=2)
    times = np.arange(len(curve))[:, None]
    last = np.maximum.accumulate(np.where(anchor, times, -radius), axis=0)
    following = np.minimum.accumulate(np.where(anchor, times, len(curve) + radius)[::-1], axis=0)[
        ::-1
    ]
    i, k = np.where(~anchor)
    a, b = last[i, k], following[i, k]
    # End the residual path at an observed anchor, or sooner when the next
    # observation is far away. Both weights sum to one or less.
    left = np.minimum((b - i) / (b - a), np.maximum(0, 1 - (i - a) / radius))
    right = np.minimum((i - a) / (b - a), np.maximum(0, 1 - (b - i) / radius))
    out = corrected.copy()
    out[i, k] += (
        left[:, None] * delta[a.clip(0), k] + right[:, None] * delta[b.clip(max=len(curve) - 1), k]
    )
    return out


def _rank(curve, src, peaks, points):
    """Reserve overlapping peaks for the channel with stronger visual support."""
    t, champ, m = np.where((peaks[_RAW] >= _MIN_RAW) & (src[:, :, None] == _INTERPOLATED))
    point = points[t, champ, m]
    offset = np.linalg.norm(curve[t, champ] - point, axis=1)
    direct = np.where((src[t] == _DETECTED)[:, :, None], curve[t], np.inf)
    owned = (np.linalg.norm(direct - point[:, None], axis=-1) < _RESERVED_RADIUS).any(1)
    rank = peaks[_FUSED, t, champ, m].clip(0, 0.65)
    margin = peaks[_MARGIN, t, champ, m].clip(-0.6, 0.6)
    quality = 0.12 + 1.6 * rank + 0.5 * margin - 0.12 * (offset / 900) ** 2
    ok = (~owned) & (offset < 1800) & (quality > 0.025)
    # Candidate peaks within 200 units of a better competing channel are reserved.
    index = np.flatnonzero(ok)
    group = np.bincount(t[index], minlength=len(curve))
    end = np.cumsum(group)[t[index]]
    for step in range(1, int(group.max())):
        i = np.flatnonzero(np.arange(len(index)) + step < end)
        a, b = index[i], index[i + step]
        near = (champ[a] != champ[b]) & (
            np.square(point[a] - point[b]).sum(1) < _CONFLICT_RADIUS**2
        )
        a, b = a[near], b[near]
        ok[np.where(quality[a] >= quality[b], b, a)] = False
    available = np.zeros(peaks[_RAW].shape, dtype=np.float32)
    available[t[ok], champ[ok], m[ok]] = quality[ok]
    return available


def _solve(frames, xy, reward):
    """Best sequence of peaks between fixed endpoints, with an explicit skip option."""
    f = frames.astype(np.float64)
    dt = f[:, None] - f
    d2 = np.square(xy[:, None].astype(float) - xy).sum(-1)
    dist = np.sqrt(d2)
    # Penalty for motion, stiffer above 55 world units per frame plus localization noise.
    cost = d2 / (16000 * (np.maximum(dt, 0) + 1)) + np.maximum(dist - 55 * dt - 85, 0) / 70
    cost[dt <= 0] = np.inf
    score = np.full(len(f), -np.inf)
    prev = np.zeros(len(f), int)
    score[0] = 0.0
    for j in range(1, len(f)):
        options = score[:j] - cost[j, :j]
        i = options.argmax()
        prev[j] = i
        score[j] = options[i] + reward[j]
    path = [len(f) - 1]
    while path[-1]:
        path.append(prev[path[-1]])
    return np.array(path[::-1]), float(score[-1] + cost[-1, 0])


def _route(fallback, src, points, quality):
    """Blend a complete route into the local estimate where evidence is strong."""
    out = fallback.copy()
    for k in range(src.shape[1]):
        edges = np.flatnonzero(np.diff(np.r_[False, src[:, k] == _INTERPOLATED, False]))
        for a, b in edges.reshape(-1, 2):
            # Bound the quadratic search even for adjacent, merged recovery spans.
            if not 6 <= b - a <= 256 or not a or b >= len(src):
                continue
            if src[a - 1, k] != _DETECTED or src[b, k] != _DETECTED:
                continue
            tick, peak = np.where(quality[a:b, k] > 0)
            if not 4 <= len(tick) <= 1024:
                continue
            t = np.r_[a - 1, a + tick, b]
            q = np.r_[0, quality[a + tick, k, peak], 0]
            xy = np.vstack([fallback[a - 1, k], points[a + tick, k, peak], fallback[b, k]])
            order, gain = _solve(t, xy, q)
            if len(order) < 6 or gain < 1.25:
                continue
            mid = t[order[1:-1]]
            if (np.diff(mid) <= 2).sum() < 3:
                continue
            grid = np.arange(a, b)
            route = np.column_stack([np.interp(grid, t[order], c[order]) for c in xy.T])
            near = np.abs(grid[:, None] - mid).min(1)
            w = np.clip(1.0 - near / 20, 0, 1)
            offset = route - fallback[a:b, k]
            # Preserve the previous estimate in stretches with no nearby support.
            norm = np.linalg.norm(offset, axis=-1)
            out[a:b, k] += (w * np.minimum(0.6, 300 / np.maximum(1, norm)))[:, None] * offset
    return out
