from __future__ import annotations

from bisect import bisect_left
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_MAP11_PATH = Path("map11.png")
Intervals = Sequence[Sequence[float]]


def _grad_mag(gray: np.ndarray) -> np.ndarray:
    """Compute normalized Sobel gradient magnitude map for edge-based matching."""
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    p99 = float(np.percentile(mag, 99.0)) + 1e-6
    return np.clip(mag / p99, 0.0, 1.0)


def _ncc_score_map(
    search_gray: np.ndarray,
    search_edge: np.ndarray,
    tpl_gray: np.ndarray,
    tpl_edge: np.ndarray,
    edge_weight: float = 0.40,
) -> np.ndarray:
    """Combined normalized cross-correlation over grayscale terrain and edges."""
    sg = cv2.matchTemplate(search_gray, tpl_gray, cv2.TM_CCOEFF_NORMED)
    se = cv2.matchTemplate(search_edge, tpl_edge, cv2.TM_CCOEFF_NORMED)
    return (1.0 - edge_weight) * sg + edge_weight * se


def _unmarked_indices(
    n_frames: int,
    fps: float,
    fractions: np.ndarray,
    exclude: Intervals,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> np.ndarray:
    """Map quantiles to distinct source frames without allocating a full video mask."""
    if n_frames <= 0 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Replay exclusions require a known frame count and frame rate")

    def boundary(seconds):
        # First frame at or after the boundary, even at fractional frame rates.
        return bisect_left(range(n_frames), seconds, key=lambda i: i / fps)

    cursor = boundary(start_s)
    end = n_frames if end_s is None else boundary(end_s)
    spans = []
    for lo, hi in sorted(exclude):
        left = min(end, boundary(lo))
        if cursor < left:
            spans.append((cursor, left))
        cursor = max(cursor, boundary(hi))
        if cursor >= end:
            break
    if cursor < end:
        spans.append((cursor, end))
    if not spans:
        raise ValueError("No frames remain for calibration after replay exclusions")

    starts, stops = np.array(spans).T
    cumulative = (stops - starts).cumsum()
    ranks = np.unique(np.rint(fractions * (cumulative[-1] - 1)).astype(int))
    span = np.searchsorted(cumulative, ranks, side="right")
    return stops[span] - (cumulative[span] - ranks)


def _calibration_frames(
    cap: cv2.VideoCapture,
    fractions: np.ndarray,
    exclude: Intervals,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> Iterator[np.ndarray]:
    """Seek only unmarked frames, retaining the original seek policy without exclusions."""
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if exclude:
        fps = cap.get(cv2.CAP_PROP_FPS)
        indices = _unmarked_indices(n_frames, fps, fractions, exclude, start_s, end_s)
        seeks = ((cv2.CAP_PROP_POS_FRAMES, int(i)) for i in indices)
    elif end_s is not None:
        seeks = (
            (cv2.CAP_PROP_POS_MSEC, (start_s + float(f) * (end_s - start_s)) * 1000)
            for f in fractions
        )
    elif n_frames > 0:
        seeks = (
            (cv2.CAP_PROP_POS_FRAMES, round(float(f) * (n_frames - 1)))
            for f in fractions
        )
    else:
        seeks = ((cv2.CAP_PROP_POS_MSEC, 0.0) for _ in fractions)
    for prop, value in seeks:
        if not cap.set(prop, value) and exclude:
            continue
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        if exclude and cap.get(cv2.CAP_PROP_POS_FRAMES) != value + 1:
            continue
        yield frame


def _sample_video_frames(
    video_path: Path,
    n_samples: int = 15,
    start_frac: float = 0.15,
    end_frac: float = 0.80,
    *,
    exclude: Intervals = (),
) -> tuple[list[np.ndarray], int, int, float, float]:
    """Sample evenly spaced frames across [start_frac, end_frac] of video duration."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = n_frames / fps if n_frames > 0 else 0.0

    # Grab extra candidates in case some are dark transitions / non-game cuts.
    fracs = np.linspace(start_frac, end_frac, max(n_samples, 4))
    frames: list[np.ndarray] = []
    try:
        for frame in _calibration_frames(cap, fracs, exclude):
            if float(frame.mean()) >= 10.0:
                frames.append(frame)
    finally:
        cap.release()
    return frames, w, h, fps, duration


def _best_template_match_in_image(
    quad_gray: np.ndarray,
    quad_edge: np.ndarray,
    map_gray: np.ndarray,
    map_edge: np.ndarray,
    min_s: int,
    max_s: int,
) -> dict[str, Any]:
    """Coarse-to-fine multi-scale match of map11 inside bottom-right quadrant."""
    qh, qw = quad_gray.shape[:2]
    max_s = min(max_s, qh, qw)
    min_s = max(32, min(min_s, max_s))

    # Coarse pass at 0.5x resolution
    c_scale = 0.5
    qgc = cv2.resize(
        quad_gray,
        (max(1, int(qw * c_scale)), max(1, int(qh * c_scale))),
        interpolation=cv2.INTER_AREA,
    )
    qec = _grad_mag(qgc)

    coarse_hits: list[tuple[float, int, int, int]] = []
    s_min_c = max(24, int(round(min_s * c_scale)))
    s_max_c = min(min(qgc.shape[0], qgc.shape[1]), int(round(max_s * c_scale)))

    step_c = max(2, int(round((s_max_c - s_min_c) / 36.0)))
    for sc in range(s_min_c, s_max_c + 1, step_c):
        tg = cv2.resize(map_gray, (sc, sc), interpolation=cv2.INTER_AREA)
        te = _grad_mag(tg)
        smap = _ncc_score_map(qgc, qec, tg, te, edge_weight=0.40)
        _, max_val, _, max_loc = cv2.minMaxLoc(smap)
        coarse_hits.append((float(max_val), sc, int(max_loc[0]), int(max_loc[1])))

    coarse_hits.sort(key=lambda t: t[0], reverse=True)

    # Deduplicate top coarse peaks across scale/location
    seeds: list[tuple[int, int, int]] = []
    for score, sc, lx, ly in coarse_hits:
        full_s = int(round(sc / c_scale))
        full_x = int(round(lx / c_scale))
        full_y = int(round(ly / c_scale))
        if all(
            abs(full_s - ps) > 10 or abs(full_x - px) > 10 or abs(full_y - py) > 10
            for ps, px, py in seeds
        ):
            seeds.append((full_s, full_x, full_y))
        if len(seeds) >= 3:
            break

    # Fine pass at full resolution around each seed
    best: dict[str, Any] = {
        "score": -1.0,
        "gray_ncc": -1.0,
        "edge_ncc": -1.0,
        "s": min_s,
        "x": 0,
        "y": 0,
    }
    margin = 10
    for fs, fx, fy in seeds:
        s_lo = max(min_s, fs - 8)
        s_hi = min(max_s, fs + 8)
        for s in range(s_lo, s_hi + 1):
            x0 = max(0, fx - margin)
            y0 = max(0, fy - margin)
            x1 = min(qw, fx + s + margin)
            y1 = min(qh, fy + s + margin)
            if x1 - x0 < s or y1 - y0 < s:
                continue
            sub_g = quad_gray[y0:y1, x0:x1]
            sub_e = quad_edge[y0:y1, x0:x1]
            tg = cv2.resize(map_gray, (s, s), interpolation=cv2.INTER_AREA)
            te = _grad_mag(tg)
            sg = cv2.matchTemplate(sub_g, tg, cv2.TM_CCOEFF_NORMED)
            se = cv2.matchTemplate(sub_e, te, cv2.TM_CCOEFF_NORMED)
            comb = 0.60 * sg + 0.40 * se
            _, max_val, _, max_loc = cv2.minMaxLoc(comb)
            if float(max_val) > best["score"]:
                mx, my = int(max_loc[0]), int(max_loc[1])
                best = {
                    "score": float(max_val),
                    "gray_ncc": float(sg[my, mx]),
                    "edge_ncc": float(se[my, mx]),
                    "s": int(s),
                    "x": int(x0 + mx),
                    "y": int(y0 + my),
                }
    return best


def _refine_with_median_frames(
    quads_gray: list[np.ndarray],
    map_gray: np.ndarray,
    init_best: dict[str, Any],
    min_s: int,
    max_s: int,
) -> dict[str, Any]:
    """Filter out non-minimap cut frames, recompute clean median, and refine ±4px."""
    s0, x0, y0 = init_best["s"], init_best["x"], init_best["y"]
    tg0 = cv2.resize(map_gray, (s0, s0), interpolation=cv2.INTER_AREA)

    # Keep frames that actually show the minimap at the detected location.
    corrs: list[tuple[float, int]] = []
    for i, qg in enumerate(quads_gray):
        patch = qg[y0 : y0 + s0, x0 : x0 + s0]
        if patch.shape != tg0.shape:
            continue
        c = float(cv2.matchTemplate(patch, tg0, cv2.TM_CCOEFF_NORMED)[0, 0])
        corrs.append((c, i))
    corrs.sort(key=lambda t: t[0], reverse=True)

    # Keep frames with correlation >= 0.45 (or top 50% if broadcast style is shifted).
    kept_idx = [i for c, i in corrs if c >= 0.45]
    if len(kept_idx) < 4:
        kept_idx = [i for _, i in corrs[: max(3, len(corrs) // 2)]]

    med_quad = np.median(np.stack([quads_gray[i] for i in kept_idx], axis=0), axis=0).astype(
        np.uint8
    )
    med_edge = _grad_mag(med_quad)
    qh, qw = med_quad.shape[:2]

    best = dict(init_best)
    best["score"] = -1.0
    margin = 6
    s_lo = max(min_s, s0 - 4)
    s_hi = min(max_s, s0 + 4, qh, qw)
    for s in range(s_lo, s_hi + 1):
        ax0 = max(0, x0 - margin)
        ay0 = max(0, y0 - margin)
        ax1 = min(qw, x0 + s + margin)
        ay1 = min(qh, y0 + s + margin)
        if ax1 - ax0 < s or ay1 - ay0 < s:
            continue
        sub_g = med_quad[ay0:ay1, ax0:ax1]
        sub_e = med_edge[ay0:ay1, ax0:ax1]
        tg = cv2.resize(map_gray, (s, s), interpolation=cv2.INTER_AREA)
        te = _grad_mag(tg)
        sg = cv2.matchTemplate(sub_g, tg, cv2.TM_CCOEFF_NORMED)
        se = cv2.matchTemplate(sub_e, te, cv2.TM_CCOEFF_NORMED)
        # Slightly stronger edge weight on the clean median since static wall lines are razor-sharp.
        comb = 0.50 * sg + 0.50 * se
        _, max_val, _, max_loc = cv2.minMaxLoc(comb)
        if float(max_val) > best["score"]:
            mx, my = int(max_loc[0]), int(max_loc[1])
            best = {
                "score": float(max_val),
                "gray_ncc": float(sg[my, mx]),
                "edge_ncc": float(se[my, mx]),
                "s": int(s),
                "x": int(ax0 + mx),
                "y": int(ay0 + my),
                "n_kept_frames": len(kept_idx),
                "n_total_frames": len(quads_gray),
            }
    return best


def detect_minimap_roi(
    video_path: str | Path,
    map11_path: str | Path | None = None,
    n_samples: int = 18,
    save_vis: str | Path | None = None,
    *,
    exclude: Intervals = (),
) -> dict[str, Any]:
    """Automatically detect exact bottom-right inner Summoner's Rift square (x, y, w, h)."""
    vpath = Path(video_path)
    mpath = Path(map11_path) if map11_path else DEFAULT_MAP11_PATH
    if not mpath.exists():
        raise FileNotFoundError(f"map11.png not found at {mpath}")

    map_bgr = cv2.imread(str(mpath), cv2.IMREAD_COLOR)
    if map_bgr is None:
        raise RuntimeError(f"Could not read map11 image: {mpath}")
    map_gray = cv2.cvtColor(map_bgr, cv2.COLOR_BGR2GRAY)
    map_edge = _grad_mag(map_gray)

    frames, W, H, fps, duration = _sample_video_frames(vpath, n_samples=n_samples, exclude=exclude)
    if not frames:
        raise RuntimeError(f"No readable frames sampled from {vpath}")

    qx0 = int(round(0.65 * W))
    qy0 = int(round(0.55 * H))
    quads_gray = [cv2.cvtColor(f[qy0:H, qx0:W], cv2.COLOR_BGR2GRAY) for f in frames]

    # Initial median across sampled frames (champion icons vanish in the median).
    # First pick frames with reasonable static brightness (avoiding black fades).
    med_quad = np.median(np.stack(quads_gray, axis=0), axis=0).astype(np.uint8)
    med_edge = _grad_mag(med_quad)

    min_s = int(round(0.14 * H))
    max_s = int(round(0.32 * H))

    init_best = _best_template_match_in_image(med_quad, med_edge, map_gray, map_edge, min_s, max_s)

    # Also test best individual frame if median score is weak (e.g., many replay/cam cuts).
    if init_best["score"] < 0.40:
        for qg in quads_gray:
            cand = _best_template_match_in_image(
                qg, _grad_mag(qg), map_gray, map_edge, min_s, max_s
            )
            if cand["score"] > init_best["score"]:
                init_best = cand

    refined = _refine_with_median_frames(quads_gray, map_gray, init_best, min_s, max_s)

    roi_x = qx0 + refined["x"]
    roi_y = qy0 + refined["y"]
    roi_s = refined["s"]
    inner_roi = {"x": int(roi_x), "y": int(roi_y), "w": int(roi_s), "h": int(roi_s)}

    # Outer padded ROI (matching ~18px border at 1080p for neural/crop pipelines)
    pad = max(8, int(round(18.0 * (roi_s / 260.0))))
    ox0 = max(0, roi_x - pad)
    oy0 = max(0, roi_y - pad)
    ox1 = min(W, roi_x + roi_s + pad)
    oy1 = min(H, roi_y + roi_s + pad)
    outer_roi = {"x": int(ox0), "y": int(oy0), "w": int(ox1 - ox0), "h": int(oy1 - oy0)}

    result = {
        "video_path": str(vpath),
        "resolution": {"width": W, "height": H},
        "fps": round(fps, 4),
        "duration_sec": round(duration, 2),
        "inner_rift_roi": inner_roi,
        "minimap_outer_roi": outer_roi,
        "confidence": round(max(0.0, min(1.0, refined["score"])), 4),
        "gray_ncc": round(refined["gray_ncc"], 4),
        "edge_ncc": round(refined["edge_ncc"], 4),
        "kept_frames": refined.get("n_kept_frames", len(quads_gray)),
        "sampled_frames": refined.get("n_total_frames", len(quads_gray)),
    }

    if save_vis:
        vis_path = Path(save_vis)
        vis_path.parent.mkdir(parents=True, exist_ok=True)
        # Pick highest-correlation sample frame for clean visualization.
        tg = cv2.resize(map_gray, (roi_s, roi_s), interpolation=cv2.INTER_AREA)
        best_fi, best_c = 0, -1.0
        for i, qg in enumerate(quads_gray):
            p = qg[refined["y"] : refined["y"] + roi_s, refined["x"] : refined["x"] + roi_s]
            if p.shape == tg.shape:
                c = float(cv2.matchTemplate(p, tg, cv2.TM_CCOEFF_NORMED)[0, 0])
                if c > best_c:
                    best_c, best_fi = c, i
        sample_q = frames[best_fi][qy0:H, qx0:W].copy()
        rx, ry, rs = refined["x"], refined["y"], roi_s
        cv2.rectangle(sample_q, (rx, ry), (rx + rs, ry + rs), (0, 255, 100), 2)

        # Side-by-side: quadrant with ROI box | detected inner crop | blended map11 overlay
        crop = frames[best_fi][roi_y : roi_y + roi_s, roi_x : roi_x + roi_s]
        crop_260 = cv2.resize(crop, (260, 260), interpolation=cv2.INTER_CUBIC)
        map_260 = cv2.resize(map_bgr, (260, 260), interpolation=cv2.INTER_AREA)
        blend = cv2.addWeighted(crop_260, 0.55, map_260, 0.45, 0)

        qh_vis = 260
        qw_vis = int(round(sample_q.shape[1] * (qh_vis / float(sample_q.shape[0]))))
        q_vis = cv2.resize(sample_q, (qw_vis, qh_vis), interpolation=cv2.INTER_AREA)
        strip = np.hstack([q_vis, crop_260, blend])
        header = np.full((34, strip.shape[1], 3), 24, dtype=np.uint8)
        txt = (
            f"{vpath.name} ({W}x{H}) | inner=({roi_x},{roi_y},{roi_s},{roi_s}) | "
            f"conf={result['confidence']:.3f} g={result['gray_ncc']:.3f} e={result['edge_ncc']:.3f}"
        )
        cv2.putText(
            header, txt, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 235), 1, cv2.LINE_AA
        )
        cv2.imwrite(str(vis_path), np.vstack([header, strip]))

    return result


def compute_clean_median_bg(
    video_path: str | Path,
    roi: dict[str, int] | tuple[int, int, int, int],
    n_samples: int = 150,
    out_size: int = 260,
    save_bg_path: str | Path | None = None,
    map11_path: str | Path | None = None,
    *,
    exclude: Intervals = (),
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute a clean out_size x out_size broadcast median background + replay detector stats."""
    if isinstance(roi, dict):
        x, y, w, h = int(roi["x"]), int(roi["y"]), int(roi["w"]), int(roi["h"])
    else:
        x, y, w, h = [int(v) for v in roi]

    frames, _, _, _, _ = _sample_video_frames(
        Path(video_path), n_samples=n_samples, start_frac=0.10, end_frac=0.90, exclude=exclude
    )
    crops: list[np.ndarray] = []
    for f in frames:
        c = f[y : y + h, x : x + w]
        if c.shape[0] != h or c.shape[1] != w:
            continue
        if float(c.mean()) < 12.0:
            continue
        crops.append(cv2.resize(c, (out_size, out_size), interpolation=cv2.INTER_AREA))

    if len(crops) < 5:
        raise RuntimeError(f"Too few valid minimap crops ({len(crops)}) from {video_path}")

    # Pass 1: initial median filtered against map11.png if available to drop non-minimap cuts.
    mpath = Path(map11_path) if map11_path else DEFAULT_MAP11_PATH
    kept = crops
    if mpath.exists():
        m_img = cv2.imread(str(mpath), cv2.IMREAD_COLOR)
        if m_img is not None:
            m_gray = cv2.cvtColor(cv2.resize(m_img, (out_size, out_size)), cv2.COLOR_BGR2GRAY)
            scored = []
            for c in crops:
                cg = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
                r = float(cv2.matchTemplate(cg, m_gray, cv2.TM_CCOEFF_NORMED)[0, 0])
                scored.append((r, c))
            good = [c for r, c in scored if r >= 0.38]
            if len(good) >= 12:
                kept = good

    init_bg = np.median(np.stack(kept, axis=0), axis=0).astype(np.uint8)
    init_gray = cv2.cvtColor(init_bg, cv2.COLOR_BGR2GRAY)

    # Pass 2: measure correlation & low-diff overlap distribution against init_bg
    # so we can reject any replay / overlay-covered crops before the final median.
    stats_all: list[tuple[float, float]] = []
    clean_crops: list[np.ndarray] = []
    for c in crops:
        cg = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        corr = float(cv2.matchTemplate(cg, init_gray, cv2.TM_CCOEFF_NORMED)[0, 0])
        diff = np.abs(c.astype(np.float32) - init_bg.astype(np.float32)).mean(axis=2)
        ov = float((diff < 22.0).mean())
        stats_all.append((corr, ov))
        if corr >= 0.58 and ov >= 0.38:
            clean_crops.append(c)

    if len(clean_crops) < 10:
        clean_crops = kept

    bg = np.median(np.stack(clean_crops, axis=0), axis=0).astype(np.uint8)
    bg_gray = cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY)

    live_corrs, live_ovs = [], []
    nonlive_count = 0
    for c in crops:
        cg = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
        corr = float(cv2.matchTemplate(cg, bg_gray, cv2.TM_CCOEFF_NORMED)[0, 0])
        diff = np.abs(c.astype(np.float32) - bg.astype(np.float32)).mean(axis=2)
        ov = float((diff < 22.0).mean())
        if corr >= 0.58 and ov >= 0.38:
            live_corrs.append(corr)
            live_ovs.append(ov)
        else:
            nonlive_count += 1

    corr_p05 = float(np.percentile(live_corrs, 5)) if live_corrs else 0.70
    ov_p05 = float(np.percentile(live_ovs, 5)) if live_ovs else 0.50
    replay_calib = {
        "n_sampled": len(crops),
        "n_clean_median": len(clean_crops),
        "n_live": len(live_corrs),
        "n_nonlive_cut": nonlive_count,
        "live_corr_median": round(float(np.median(live_corrs)), 4) if live_corrs else 0.0,
        "live_corr_p05": round(corr_p05, 4),
        "live_ov_median": round(float(np.median(live_ovs)), 4) if live_ovs else 0.0,
        "live_ov_p05": round(ov_p05, 4),
        "corr_thresh": round(max(0.48, min(0.72, corr_p05 - 0.14)), 3),
        "ov_thresh": round(max(0.30, min(0.55, ov_p05 - 0.14)), 3),
    }

    if save_bg_path:
        p = Path(save_bg_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), bg)

    return bg, replay_calib
