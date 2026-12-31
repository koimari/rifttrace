from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

NUM_QUERY = 10
PROTO_SIZE = 32
DEFAULT_STYLE = SimpleNamespace(
    r_inner=10.8,
    ring_thickness=2.0,
    shadow_extra_px=1.1,
    shadow_alpha=0.65,
    blue_ring_rgb=[66, 158, 188],
    red_ring_rgb=[196, 68, 62],
    outer_border_px=0.9,
    outer_border_alpha=0.9,
)


def _rgb_to_bgr(rgb: Sequence[int]) -> tuple[int, int, int]:
    return (int(rgb[2]), int(rgb[1]), int(rgb[0]))


def render_champion_patch(
    icon_bgr: np.ndarray,
    team: int,
    style: SimpleNamespace = DEFAULT_STYLE,
    inner_scale: float = 1.0,
    radius_scale: float = 1.0,
    ring_rgb_override: tuple[int, int, int] | None = None,
    ss: int = 3,
    patch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Render an anti-aliased circular champion icon with team ring & drop shadow.

    Returns (patch_bgr, alpha_mask_01, inner_circle_mask_01) of shape (S, S, 3), (S, S), (S, S).
    """
    r_in = style.r_inner * radius_scale
    r_ring = (style.r_inner + style.ring_thickness) * radius_scale
    r_border = r_ring + style.outer_border_px * radius_scale
    r_shadow = r_border + style.shadow_extra_px * radius_scale

    if patch_size is None:
        half = int(math.ceil(r_shadow + 2.0))
        patch_size = 2 * half + 1
    center = (patch_size - 1) / 2.0

    hi_size = patch_size * ss
    hi_c = center * ss + (ss - 1) / 2.0

    yy, xx = np.mgrid[0:hi_size, 0:hi_size].astype(np.float32)
    dist = np.sqrt((xx - hi_c) ** 2 + (yy - hi_c) ** 2)

    # Crop/scale champion square portrait slightly inside (mirrors Riot's in-game zoom)
    h, w = icon_bgr.shape[:2]
    crop_frac = float(np.clip(0.88 / max(inner_scale, 0.5), 0.72, 1.0))
    crop_px = max(8, int(round(min(h, w) * crop_frac)))
    x0 = (w - crop_px) // 2
    y0 = (h - crop_px) // 2
    cropped = icon_bgr[y0 : y0 + crop_px, x0 : x0 + crop_px]
    # Place inside circle diameter
    dia_hi = max(4, int(round(2.0 * r_in * ss)))
    portrait_hi = cv2.resize(cropped, (dia_hi, dia_hi), interpolation=cv2.INTER_LINEAR)

    canvas_bgr = np.zeros((hi_size, hi_size, 3), dtype=np.float32)
    canvas_a = np.zeros((hi_size, hi_size), dtype=np.float32)

    # 1. Soft dark shadow halo
    shadow_a = np.clip((r_shadow * ss - dist) / max(style.shadow_extra_px * ss, 1.0), 0.0, 1.0)
    shadow_a = (shadow_a**1.4) * style.shadow_alpha
    canvas_a = shadow_a

    # 2. Dark outer border right around colored ring
    if style.outer_border_px > 0:
        border_m = np.clip((r_border * ss - dist) + 0.5, 0.0, 1.0)
        ba = border_m * style.outer_border_alpha
        canvas_a = np.maximum(canvas_a, ba)

    # 3. Solid Blue/Red team ring
    ring_rgb = (
        ring_rgb_override
        if ring_rgb_override is not None
        else (style.blue_ring_rgb if team == 0 else style.red_ring_rgb)
    )
    ring_bgr = np.array(_rgb_to_bgr(ring_rgb), dtype=np.float32)
    ring_m = np.clip((r_ring * ss - dist) + 0.5, 0.0, 1.0)
    canvas_bgr = (
        canvas_bgr * (1.0 - ring_m[:, :, None]) + ring_bgr[None, None, :] * ring_m[:, :, None]
    )
    canvas_a = np.maximum(canvas_a, ring_m)

    # 4. Circular champion portrait
    px0 = int(round(hi_c - dia_hi / 2.0))
    py0 = int(round(hi_c - dia_hi / 2.0))
    px1 = px0 + dia_hi
    py1 = py0 + dia_hi
    full_portrait = np.zeros((hi_size, hi_size, 3), dtype=np.float32)
    sx0, sy0 = max(0, px0), max(0, py0)
    sx1, sy1 = min(hi_size, px1), min(hi_size, py1)
    full_portrait[sy0:sy1, sx0:sx1] = portrait_hi[sy0 - py0 : sy1 - py0, sx0 - px0 : sx1 - px0]

    inner_m = np.clip((r_in * ss - dist) + 0.5, 0.0, 1.0)
    canvas_bgr = canvas_bgr * (1.0 - inner_m[:, :, None]) + full_portrait * inner_m[:, :, None]
    canvas_a = np.maximum(canvas_a, inner_m)

    # Downsample with AREA interpolation for crisp anti-aliased edges
    patch_bgr = cv2.resize(canvas_bgr, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
    alpha = cv2.resize(canvas_a, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
    inner_mask = cv2.resize(inner_m, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
    return (
        np.clip(patch_bgr, 0, 255).astype(np.float32),
        np.clip(alpha, 0.0, 1.0).astype(np.float32),
        np.clip(inner_mask, 0.0, 1.0).astype(np.float32),
    )


def build_proto_icons(roster_players: list[dict[str, Any]]) -> np.ndarray:
    """Build ringed (10, 3, 32, 32) float32 RGB proto_icons from Data Dragon PNGs."""
    protos = np.empty((NUM_QUERY, 3, PROTO_SIZE, PROTO_SIZE), dtype=np.float32)
    for k, p in enumerate(roster_players):
        team = 0 if k < 5 else 1
        img_path = Path(p["icon"])
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Missing champion PNG: {img_path}")
        bgr48 = cv2.resize(bgr, (48, 48), interpolation=cv2.INTER_AREA)
        sp_bgr, sp_alpha, _ = render_champion_patch(bgr48, team=team, style=DEFAULT_STYLE)
        bg = np.full_like(sp_bgr, 28.0, dtype=np.float32)
        a3 = sp_alpha[:, :, None]
        comp = np.clip(sp_bgr * a3 + bg * (1.0 - a3), 0, 255).astype(np.uint8)
        crop32 = cv2.resize(comp, (PROTO_SIZE, PROTO_SIZE), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(crop32, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        protos[k] = np.transpose(rgb, (2, 0, 1))
    return protos
