from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MAP_SIZE = 260
DET_SIZE = 256
FEAT_SIZE = 128
STRIDE = 2
IN_CHANNELS = 12
PROTO_SIZE = 32
ID_DIM = 64
PRIOR_BIAS = -2.19


@dataclass(frozen=True)
class ModelConfig:
    tier: str = "small"
    in_channels: int = IN_CHANNELS
    enc_channels: tuple[int, int, int] = (48, 96, 192)  # 128, 64, 32
    dec_channels: tuple[int, int] = (96, 64)  # 64, 128
    feat_dim: int = 64
    id_dim: int = ID_DIM
    crop_channels: tuple[int, int, int, int] = (32, 48, 64, 96)
    proto_channels: tuple[int, int, int, int] = (32, 48, 80, 96)
    crop_size: int = PROTO_SIZE
    crop_span_px: float = 32.0
    det_size: int = DET_SIZE
    feat_size: int = FEAT_SIZE
    map_size: int = MAP_SIZE
    blocks_per_stage: int = 2
    architecture: str = "TemporalProtoUNet"


TIER_CONFIGS: dict[str, ModelConfig] = {
    "small": ModelConfig(
        tier="small",
        enc_channels=(40, 80, 144),
        dec_channels=(80, 56),
        feat_dim=64,
        id_dim=ID_DIM,
        crop_channels=(24, 40, 64, 64),
        proto_channels=(24, 40, 64, 64),
        blocks_per_stage=1,
    ),
    "medium": ModelConfig(
        tier="medium",
        enc_channels=(64, 128, 224),
        dec_channels=(128, 96),
        feat_dim=64,
        id_dim=ID_DIM,
        crop_channels=(24, 40, 64, 64),
        proto_channels=(32, 48, 80, 80),
        blocks_per_stage=2,
    ),
}


def get_tier_config(tier: str = "small", **overrides: Any) -> ModelConfig:
    if tier not in TIER_CONFIGS:
        raise ValueError(f"Unknown tier {tier!r}. Expected one of {sorted(TIER_CONFIGS)}.")
    base = asdict(TIER_CONFIGS[tier])
    base.update(overrides)
    return ModelConfig(**base)


class ConvBNSiLU(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        s: int = 1,
        p: int | None = None,
        g: int = 1,
    ) -> None:
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride=s, padding=p, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class ResBlock(nn.Module):
    """Standard residual Conv+BN+SiLU block (great Tensor Core throughput & ONNX export)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            self.skip: nn.Module = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, padding=0, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return self.act(h + self.skip(x))


class UpFuse(nn.Module):
    """Bilinear upsample + concat skip + residual fusion."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, num_blocks: int = 1) -> None:
        super().__init__()
        self.proj = ConvBNSiLU(in_ch + skip_ch, out_ch, k=1, s=1, p=0)
        self.blocks = nn.Sequential(
            *[ResBlock(out_ch, out_ch, stride=1) for _ in range(num_blocks)]
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.blocks(self.proj(torch.cat([x, skip], dim=1)))


class ProtoEncoder(nn.Module):
    """Dynamic prototype encoder for ringed 32x32 Data Dragon champion icons.

    Outputs BOTH:
      - spatial_protos: (N, feat_dim) L2-normalized vectors for dense heatmap correlation
      - id_protos:      (N, id_dim)   L2-normalized vectors for fine-grained crop re-ID
    """

    def __init__(
        self,
        feat_dim: int = 64,
        id_dim: int = ID_DIM,
        channels: tuple[int, int, int, int] = (24, 40, 64, 64),
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        self.net = nn.Sequential(
            ConvBNSiLU(3, c1, k=3, s=2),  # 16x16
            ResBlock(c1, c2, stride=2),  # 8x8
            ResBlock(c2, c3, stride=2),  # 4x4
            ConvBNSiLU(c3, c4, k=3, s=2),  # 2x2
        )
        flat_dim = c4 * 4
        self.spatial_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, feat_dim, bias=False),
            nn.LayerNorm(feat_dim),
        )
        self.id_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, id_dim, bias=False),
            nn.LayerNorm(id_dim),
        )
        self.team_emb_spatial = nn.Embedding(2, feat_dim)
        self.team_emb_id = nn.Embedding(2, id_dim)
        nn.init.normal_(self.team_emb_spatial.weight, std=0.05)
        nn.init.normal_(self.team_emb_id.weight, std=0.05)

    def forward(
        self, crops: torch.Tensor, teams: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        crops: (N, 3, 32, 32) RGB in [0, 1]
        teams: (N,) long in {0, 1}
        returns: (spatial_protos (N, feat_dim), id_protos (N, id_dim))
        """
        h = self.net(crops)
        zs = self.spatial_proj(h) + self.team_emb_spatial(teams)
        zi = self.id_proj(h) + self.team_emb_id(teams)
        zs = F.normalize(zs.float(), p=2, dim=-1, eps=1e-6).to(crops.dtype)
        zi = F.normalize(zi.float(), p=2, dim=-1, eps=1e-6).to(crops.dtype)
        return zs, zi


class CropIdHead(nn.Module):
    """Lightweight GPU crop-identity CNN (~150k params).

    Replaces slow CPU `reid.pt` cropping: runs directly on GPU `F.grid_sample`
    32x32 patches extracted from the center frame `I_t`.
    """

    def __init__(
        self,
        id_dim: int = ID_DIM,
        channels: tuple[int, int, int, int] = (24, 40, 64, 64),
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = channels
        self.net = nn.Sequential(
            ConvBNSiLU(3, c1, k=3, s=2),  # 16x16
            ResBlock(c1, c2, stride=2),  # 8x8
            ResBlock(c2, c3, stride=2),  # 4x4
            ConvBNSiLU(c3, c4, k=3, s=2),  # 2x2
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c4 * 4, id_dim, bias=False),
            nn.LayerNorm(id_dim),
        )
        self.team_emb = nn.Embedding(2, id_dim)
        nn.init.normal_(self.team_emb.weight, std=0.05)

    def forward(self, crops: torch.Tensor, teams: torch.Tensor | None = None) -> torch.Tensor:
        """
        crops: (N, 3, 32, 32) RGB in [0, 1]
        teams: optional (N,) long in {0, 1}
        returns: (N, id_dim) L2-normalized embeddings
        """
        z = self.proj(self.net(crops))
        if teams is not None:
            z = z + self.team_emb(teams)
        return F.normalize(z.float(), p=2, dim=-1, eps=1e-6).to(crops.dtype)


def build_crop_grid(
    centers_xy_norm: torch.Tensor,
    crop_size: int = PROTO_SIZE,
    crop_span_px: float = 32.0,
    img_size: int = DET_SIZE,
) -> torch.Tensor:
    """Build affine `F.grid_sample` grids centered at `centers_xy_norm`.

    centers_xy_norm: (B, N, 2) in `[0, 1]` top-left normalized image coordinates.
    returns: (B, N, crop_size, crop_size, 2) sampling grid in `[-1, 1]`.
    """
    B, N, _ = centers_xy_norm.shape
    device = centers_xy_norm.device
    # Use float32 for accurate sampling grid coordinates even under FP16 autocast
    half_span = crop_span_px / float(
        img_size
    )  # full span in [-1, 1] coords is 2 * (span/2) / img_size
    lin = torch.linspace(-1.0, 1.0, crop_size, device=device, dtype=torch.float32) * half_span
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")  # (cs, cs)
    base_grid = torch.stack([gx, gy], dim=-1)  # (cs, cs, 2)

    centers_m11 = centers_xy_norm.float() * 2.0 - 1.0  # (B, N, 2)
    return centers_m11[:, :, None, None, :] + base_grid[None, None, :, :, :]


def sample_crops_gpu(
    img: torch.Tensor,
    centers_xy_norm: torch.Tensor,
    crop_size: int = PROTO_SIZE,
    crop_span_px: float = 32.0,
) -> torch.Tensor:
    """Differentiable pure-GPU `F.grid_sample` crop extraction.

    img:             (B, 3, H, W) RGB in [0, 1]
    centers_xy_norm: (B, N, 2) in `[0, 1]` top-left normalized coords
    returns:         (B, N, 3, crop_size, crop_size)
    """
    B, N, _ = centers_xy_norm.shape
    _, C, H, W = img.shape
    grid = build_crop_grid(
        centers_xy_norm, crop_size=crop_size, crop_span_px=crop_span_px, img_size=W
    )
    # Reshape all N crops for one batch into a wide (B, C, H, W) -> (B, N*cs, cs, 2) call
    grid_flat = grid.reshape(B, N * crop_size, crop_size, 2)
    sampled = F.grid_sample(
        img.float(),
        grid_flat,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    # (B, C, N*cs, cs) -> (B, C, N, cs, cs) -> (B, N, C, cs, cs)
    crops = sampled.view(B, C, N, crop_size, crop_size).permute(0, 2, 1, 3, 4).contiguous()
    return crops.to(img.dtype)


def sample_crops_flat_gpu(
    img: torch.Tensor,
    batch_idx: torch.Tensor,
    centers_xy_norm: torch.Tensor,
    crop_size: int = PROTO_SIZE,
    crop_span_px: float = 32.0,
) -> torch.Tensor:
    """Extract crops for arbitrary sparse `(batch_idx[i], centers_xy_norm[i])` peaks on GPU.

    Uses a single zero-copy padded 2D `F.grid_sample` over `(B, 3, H, W)` so full
    images are NEVER duplicated even when thousands of peaks fire in one batch.

    img:             (B, 3, H, W)
    batch_idx:       (M,) long in [0, B)
    centers_xy_norm: (M, 2) in [0, 1] top-left normalized coords
    returns:         (M, 3, crop_size, crop_size)
    """
    M = int(batch_idx.shape[0])
    if M == 0:
        return img.new_empty((0, img.shape[1], crop_size, crop_size))
    B, C, H, W = img.shape
    device = img.device

    # Group sparse peaks by batch index on GPU without copying `img`
    counts = torch.bincount(batch_idx, minlength=B)
    max_per_b = int(counts.max().item())
    order = torch.argsort(batch_idx, stable=True)
    b_sorted = batch_idx.index_select(0, order)
    xy_sorted = centers_xy_norm.index_select(0, order)
    starts = torch.cumsum(counts, dim=0) - counts
    slots = torch.arange(M, device=device) - starts.index_select(0, b_sorted)

    half_span = crop_span_px / float(W)
    lin = torch.linspace(-1.0, 1.0, crop_size, device=device, dtype=torch.float32) * half_span
    gy, gx = torch.meshgrid(lin, lin, indexing="ij")
    base_grid = torch.stack([gx, gy], dim=-1)  # (cs, cs, 2)

    grid_pad = torch.zeros(
        (B, max_per_b, crop_size, crop_size, 2), device=device, dtype=torch.float32
    )
    centers_m11 = xy_sorted.float() * 2.0 - 1.0
    grid_pad[b_sorted, slots] = centers_m11[:, None, None, :] + base_grid[None, :, :, :]

    sampled = F.grid_sample(
        img.float(),
        grid_pad.view(B, max_per_b * crop_size, crop_size, 2),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    sampled = sampled.view(B, C, max_per_b, crop_size, crop_size).permute(0, 2, 1, 3, 4)
    crops_sorted = sampled[b_sorted, slots]

    # Restore original peak order
    crops = torch.empty_like(crops_sorted)
    crops.index_copy_(0, order, crops_sorted)
    return crops.to(img.dtype)


def pack_temporal_input(
    frames: torch.Tensor,
    bg: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 12-channel `[I_{t-1}, I_t, I_{t+1}, |I_t - bg|]` on device.

    frames: (B, 3, 3, H, W) RGB in [0, 1]  OR  (B, 3, H, W) single frame (repeated 3x)
    bg:     (B, 3, H, W) or (1, 3, H, W) or (3, H, W) RGB in [0, 1]
    returns: (x_12ch (B, 12, H, W), center_frame (B, 3, H, W))
    """
    if frames.ndim == 4:
        # Single-frame convenience mode: repeat 3x
        f0 = f1 = f2 = frames
    elif frames.ndim == 5 and frames.shape[1] == 3:
        f0, f1, f2 = frames[:, 0], frames[:, 1], frames[:, 2]
    else:
        raise ValueError(
            f"Expected frames shape (B,3,3,H,W) or (B,3,H,W), got {tuple(frames.shape)}"
        )

    if bg.ndim == 3:
        bg = bg.unsqueeze(0)
    if bg.shape[0] == 1 and f1.shape[0] > 1:
        bg = bg.expand(f1.shape[0], -1, -1, -1)
    bg = bg.to(device=f1.device, dtype=f1.dtype)
    diff = (f1 - bg).abs()
    x = torch.cat([f0, f1, f2, diff], dim=1)
    return x, f1


def feat_to_px(
    ix: float | torch.Tensor,
    iy: float | torch.Tensor,
    dx: float | torch.Tensor,
    dy: float | torch.Tensor,
    feat_size: int = FEAT_SIZE,
    map_size: int = MAP_SIZE,
):
    """Exact inverse of align_corners=False for cell-centered offset in [-0.5, 0.5]."""
    scale = float(map_size) / float(feat_size)
    cx_px = (ix + 0.5 + dx) * scale - 0.5
    cy_px = (iy + 0.5 + dy) * scale - 0.5
    return cx_px, cy_px


def px_to_norm(cx_px: float, cy_px: float, map_size: int = MAP_SIZE) -> tuple[float, float]:
    """Convert 260x260 top-left pixels to Summoner's Rift [0, 100] bottom-left."""
    x_norm = float(np.clip(cx_px / map_size * 100.0, 0.0, 100.0))
    y_norm = float(np.clip((1.0 - cy_px / map_size) * 100.0, 0.0, 100.0))
    return x_norm, y_norm


def _nms_2d(hm: torch.Tensor, kernel: int = 3) -> torch.Tensor:
    pad = kernel // 2
    hmax = F.max_pool2d(hm, kernel_size=kernel, stride=1, padding=pad)
    return hm * (hm == hmax).to(hm.dtype)
