from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import (
    DET_SIZE,
    FEAT_SIZE,
    ID_DIM,
    IN_CHANNELS,
    MAP_SIZE,
    PRIOR_BIAS,
    PROTO_SIZE,
    ConvBNSiLU,
    CropIdHead,
    ProtoEncoder,
    ResBlock,
    UpFuse,
    _nms_2d,
    feat_to_px,
    pack_temporal_input,
    sample_crops_flat_gpu,
    sample_crops_gpu,
)


@dataclass(frozen=True)
class ModelConfigV4:
    tier: str = "small"
    in_channels: int = IN_CHANNELS
    enc_channels: tuple[int, int, int] = (40, 80, 144)  # 128, 64, 32
    dec_channels: tuple[int, int] = (80, 56)  # 64, 128
    feat_dim: int = 64
    id_dim: int = ID_DIM
    crop_channels: tuple[int, int, int, int] = (24, 40, 64, 64)
    proto_channels: tuple[int, int, int, int] = (24, 40, 64, 64)
    belief_hidden: int = 16
    belief_blur_kernel: int = 5
    belief_blur_sigma: float = 1.4
    crop_size: int = PROTO_SIZE
    crop_span_px: float = 32.0
    det_size: int = DET_SIZE
    feat_size: int = FEAT_SIZE
    map_size: int = MAP_SIZE
    blocks_per_stage: int = 1
    architecture: str = "WorldModelProtoUNet"


TIER_CONFIGS_V4: dict[str, ModelConfigV4] = {
    "small": ModelConfigV4(
        tier="small",
        enc_channels=(40, 80, 144),
        dec_channels=(80, 56),
        feat_dim=64,
        id_dim=ID_DIM,
        crop_channels=(24, 40, 64, 64),
        proto_channels=(24, 40, 64, 64),
        belief_hidden=12,
        blocks_per_stage=1,
    ),
    "medium": ModelConfigV4(
        tier="medium",
        enc_channels=(64, 128, 224),
        dec_channels=(128, 96),
        feat_dim=64,
        id_dim=ID_DIM,
        crop_channels=(24, 40, 64, 64),
        proto_channels=(32, 48, 80, 80),
        belief_hidden=16,
        blocks_per_stage=2,
    ),
}


def get_tier_config_v4(tier: str = "small", **overrides: Any) -> ModelConfigV4:
    if tier not in TIER_CONFIGS_V4:
        raise ValueError(f"Unknown tier {tier!r}. Expected one of {sorted(TIER_CONFIGS_V4)}.")
    base = asdict(TIER_CONFIGS_V4[tier])
    base.update(overrides)
    return ModelConfigV4(**base)


def _make_gaussian_kernel_2d(kernel_size: int = 5, sigma: float = 1.4) -> torch.Tensor:
    """Create a normalized 2D Gaussian blur kernel of shape (1, 1, K, K)."""
    coords = torch.arange(kernel_size, dtype=torch.float32) - (kernel_size - 1) * 0.5
    g1d = torch.exp(-0.5 * (coords / max(sigma, 1e-6)) ** 2)
    g2d = torch.outer(g1d, g1d)
    g2d = g2d / g2d.sum().clamp(min=1e-8)
    return g2d.view(1, 1, kernel_size, kernel_size)


def _same_team_max_other(x: torch.Tensor, teams: torch.Tensor) -> torch.Tensor:
    """Exact O(B*K*H*W) permutation-equivariant max over same-team OTHER channels.

    x:     (B, K, H, W) non-negative or arbitrary real tensor
    teams: (B, K) long in {0, 1}
    returns: (B, K, H, W) where entry (b, k, y, x) is max_{j != k, teams[b, j] == teams[b, k]} x[b, j, y, x].
             If a champion has no same-team peers, returns 0.0 at that channel.
    """
    B, K, H, W = x.shape
    out = x.new_zeros((B, K, H, W))
    neg_inf = torch.tensor(-1e4, device=x.device, dtype=x.dtype)

    for team_id in (0, 1):
        t_mask = teams.eq(team_id)  # (B, K)
        if not t_mask.any():
            continue
        t_mask_4d = t_mask[:, :, None, None]
        x_team = torch.where(t_mask_4d, x, neg_inf)
        # Top-2 values and indices along channel dim
        top2_vals, top2_idx = torch.topk(x_team, k=min(2, K), dim=1)
        top1_val = top2_vals[:, 0:1, :, :]  # (B, 1, H, W)
        top1_idx = top2_idx[:, 0:1, :, :]  # (B, 1, H, W)
        if K >= 2:
            top2_val = top2_vals[:, 1:2, :, :]  # (B, 1, H, W)
            # If channel count in this team for sample b is < 2, fallback to 0.0
            has_peer = t_mask.sum(dim=1).view(B, 1, 1, 1) >= 2
            top2_safe = torch.where(has_peer, top2_val, x.new_zeros(()))
            top1_safe = torch.where(has_peer, top1_val, x.new_zeros(()))
        else:
            top2_safe = x.new_zeros((B, 1, H, W))
            top1_safe = x.new_zeros((B, 1, H, W))

        ch_idx = torch.arange(K, device=x.device).view(1, K, 1, 1)
        is_top1 = ch_idx.eq(top1_idx)
        max_other_t = torch.where(is_top1, top2_safe, top1_safe)
        out = torch.where(t_mask_4d, max_other_t, out)

    return out


class BeliefFusionBlock(nn.Module):
    """Lightweight permutation-equivariant spatial world-model map fusion block.

    Applies identical shared weights to every champion slot `k` using 6 channels:
      [vis_hm_logits_k, prev_belief_k, prev_belief_blur_k,
       same_team_max_other_vis_k, same_team_max_other_bel_k, own_team_obj_prob]

    Because every operation is either per-channel spatial convolution or symmetric
    reduction (`max` over same-team peers), permuting the 5 Blue or 5 Red slots
    produces the **exact** same permutation of outputs (`max_abs_diff < 1e-5`).
    """

    IN_CH = 6

    def __init__(
        self,
        hidden_ch: int = 12,
        blur_kernel: int = 5,
        blur_sigma: float = 1.4,
    ) -> None:
        super().__init__()
        self.blur_kernel = blur_kernel
        self.blur_pad = blur_kernel // 2
        self.register_buffer(
            "gauss_kernel",
            _make_gaussian_kernel_2d(blur_kernel, blur_sigma),
            persistent=True,
        )

        # Compact depthwise-separable + pointwise residual fusion head
        # Runs on (B*K, 6, H, W) so keeping FLOPs small preserves high RTX 3050 FPS.
        self.conv_in = nn.Conv2d(self.IN_CH, hidden_ch, kernel_size=1, bias=False)
        self.bn_in = nn.BatchNorm2d(hidden_ch)
        self.dw = nn.Conv2d(
            hidden_ch,
            hidden_ch,
            kernel_size=3,
            padding=1,
            groups=hidden_ch,
            bias=False,
        )
        self.pw = nn.Conv2d(hidden_ch, hidden_ch, kernel_size=1, bias=False)
        self.bn_mid = nn.BatchNorm2d(hidden_ch)
        self.act = nn.SiLU(inplace=True)
        self.head = nn.Conv2d(hidden_ch, 1, kernel_size=1, bias=True)

        # Near-zero residual init so warm-starting from v3 starts at v3 accuracy
        nn.init.normal_(self.head.weight, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def blur_belief(self, prev_belief: torch.Tensor) -> torch.Tensor:
        """Apply fixed 5x5 Gaussian motion-expanded halo identically to every channel."""
        B, K, H, W = prev_belief.shape
        x = prev_belief.reshape(B * K, 1, H, W)
        k = self.gauss_kernel.to(device=x.device, dtype=x.dtype)
        blurred = F.conv2d(x, k, padding=self.blur_pad)
        return blurred.view(B, K, H, W)

    def forward(
        self,
        vis_hm_logits: torch.Tensor,
        prev_belief: torch.Tensor | None,
        obj_probs: torch.Tensor,
        teams: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse visual heatmap logits with previous belief map.

        vis_hm_logits: (B, K, H, W)
        prev_belief:   (B, K, H, W) in [0, 1] or None (defaults to zeros)
        obj_probs:     (B, 2, H, W) in [0, 1]
        teams:         (B, K) long in {0, 1}
        returns:       (hm_logits (B, K, H, W), next_belief (B, K, H, W) detached)
        """
        B, K, H, W = vis_hm_logits.shape
        if teams.ndim == 1:
            teams = teams.unsqueeze(0).expand(B, -1)

        if prev_belief is None:
            bel = vis_hm_logits.new_zeros((B, K, H, W))
        else:
            bel = prev_belief.to(device=vis_hm_logits.device, dtype=vis_hm_logits.dtype)

        bel_blur = self.blur_belief(bel)
        vis_probs = torch.sigmoid(vis_hm_logits.float()).to(vis_hm_logits.dtype)

        # Exact permutation-equivariant same-team peer summaries
        other_vis = _same_team_max_other(vis_probs, teams)
        other_bel = _same_team_max_other(bel_blur, teams)

        # Gather own-team objectness probability per champion slot
        t_idx = teams.view(B, K, 1, 1).expand(B, K, H, W)
        own_obj = torch.gather(obj_probs.to(vis_hm_logits.dtype), dim=1, index=t_idx)

        # Stack per-champion inputs into (B*K, 6, H, W)
        fused_in = torch.stack(
            [vis_hm_logits, bel, bel_blur, other_vis, other_bel, own_obj],
            dim=2,
        ).reshape(B * K, self.IN_CH, H, W)

        # Keep head dtype aligned with input (handles FP16 autocast or raw FP16 cleanly)
        w_dtype = self.conv_in.weight.dtype
        if fused_in.dtype != w_dtype:
            fused_in = fused_in.to(w_dtype)

        h = self.act(self.bn_in(self.conv_in(fused_in)))
        h = self.act(self.bn_mid(self.pw(self.dw(h))))
        delta = self.head(h).view(B, K, H, W).to(vis_hm_logits.dtype)

        hm_logits = vis_hm_logits + delta
        next_belief = torch.sigmoid(hm_logits.float()).detach().to(vis_hm_logits.dtype)
        return hm_logits, next_belief


class LiveSpriteBank:
    """Online live-sprite appearance memory anchored to Data Dragon prototypes.

    Reusable across both `TemporalProtoUNet` (v3) and `WorldModelProtoUNet` (v4).
    Maintains an EMA of clean, isolated, identity-confirmed live minimap crops
    per champion and blends them smoothly with Data Dragon prototypes:
      eff_proto[i] = L2Norm((1 - alpha_i) * dd_protos[i] + alpha_i * live_protos[i])

    Strict anti-poisoning update gate prevents 5v5 collisions or misidentifications
    (e.g. Jhin <-> Anivia at 720p) from ever corrupting the memory bank:
      1. `conf >= min_conf` (default 0.72)
      2. Nearest other detected champion distance >= `min_iso_dist_u` (default 8.0u
         = 10.24 px on 128x128)
      3. Cosine similarity to Data Dragon anchor `dd_protos[i] >= min_dd_sim` (0.35)
      4. Ranks #1 within its 5-champion team against `dd_protos` by margin >= `min_dd_margin` (0.08)
    """

    def __init__(
        self,
        dd_protos: torch.Tensor,
        teams: torch.Tensor,
        *,
        alpha_max: float = 0.65,
        alpha_ramp_updates: float = 20.0,
        ema_momentum: float = 0.85,
        min_conf: float = 0.72,
        min_iso_dist_u: float = 8.0,
        min_dd_sim: float = 0.35,
        min_dd_margin: float = 0.08,
        detect_conf_thresh: float = 0.25,
    ) -> None:
        self.alpha_max = float(alpha_max)
        self.alpha_ramp_updates = float(max(alpha_ramp_updates, 1.0))
        self.ema_momentum = float(ema_momentum)
        self.min_conf = float(min_conf)
        self.min_iso_dist_u = float(min_iso_dist_u)
        self.min_dd_sim = float(min_dd_sim)
        self.min_dd_margin = float(min_dd_margin)
        self.detect_conf_thresh = float(detect_conf_thresh)
        self.reset(dd_protos, teams)

    def reset(self, dd_protos: torch.Tensor, teams: torch.Tensor) -> None:
        """Reset bank to fresh Data Dragon prototypes with zero live updates."""
        self.dd_protos = F.normalize(dd_protos.detach().float(), p=2, dim=-1, eps=1e-6).clone()
        self.live_protos = self.dd_protos.clone()
        self.teams = teams.detach().long().clone()
        self.num_champs = int(self.dd_protos.shape[0])
        self.update_counts = torch.zeros(
            self.num_champs, dtype=torch.long, device=self.dd_protos.device
        )

    @property
    def alphas(self) -> torch.Tensor:
        """Per-champion blend weight in `[0.0, alpha_max]`."""
        return (self.alpha_max * (self.update_counts.float() / self.alpha_ramp_updates)).clamp(
            0.0, self.alpha_max
        )

    def effective_protos(self) -> torch.Tensor:
        """Return anchored L2-normalized effective prototypes `(K, D_id)`."""
        a = self.alphas.unsqueeze(-1)
        blended = (1.0 - a) * self.dd_protos + a * self.live_protos
        return F.normalize(blended, p=2, dim=-1, eps=1e-6)

    def _within_team_sim_margin(
        self,
        embs: torch.Tensor,
        protos: torch.Tensor,
        teams: torch.Tensor,
        champ_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute self cosine similarity and within-team #1 runner-up margin."""
        device = embs.device
        e = F.normalize(embs.float(), p=2, dim=-1, eps=1e-6)
        p = protos.to(device=device, dtype=torch.float32)
        t = teams.to(device=device, dtype=torch.long)
        K = p.shape[0]

        if champ_idx is not None:
            # e: (N, D), champ_idx: (N,)
            ak = champ_idx.to(device=device, dtype=torch.long)
            sims_all = e @ p.T  # (N, K)
            self_sim = sims_all.gather(1, ak.unsqueeze(1)).squeeze(1)
            at = t.index_select(0, ak) if t.shape[0] == K else t
            same_team = t.unsqueeze(0).eq(at.unsqueeze(1))  # (N, K)
            not_self = torch.arange(K, device=device).unsqueeze(0).ne(ak.unsqueeze(1))
            rival_mask = same_team & not_self
            best_rival = sims_all.masked_fill(~rival_mask, -2.0).max(dim=1).values
            margin = torch.where(rival_mask.any(dim=1), self_sim - best_rival, self_sim)
            return self_sim, margin

        if e.ndim == 2 and e.shape[0] == K:
            sims_all = e @ p.T  # (K, K)
            self_sim = sims_all.diagonal()
            same_team = t.unsqueeze(1).eq(t.unsqueeze(0))  # (K, K)
            not_self = ~torch.eye(K, dtype=torch.bool, device=device)
            rival_mask = same_team & not_self
            best_rival = sims_all.masked_fill(~rival_mask, -2.0).max(dim=1).values
            margin = torch.where(rival_mask.any(dim=1), self_sim - best_rival, self_sim)
            return self_sim, margin

        if e.ndim == 3 and e.shape[1] == K:
            B = e.shape[0]
            sims_all = torch.matmul(e, p.T)  # (B, K, K)
            self_sim = sims_all.diagonal(dim1=1, dim2=2)  # (B, K)
            same_team = t.unsqueeze(1).eq(t.unsqueeze(0))  # (K, K)
            not_self = ~torch.eye(K, dtype=torch.bool, device=device)
            rival_mask = (same_team & not_self).unsqueeze(0).expand(B, -1, -1)
            best_rival = sims_all.masked_fill(~rival_mask, -2.0).max(dim=-1).values
            margin = torch.where(rival_mask.any(dim=-1), self_sim - best_rival, self_sim)
            return self_sim, margin

        # General (N, D) against all K prototypes -> return (N, K) sim & margin
        sims_all = e @ p.T  # (N, K)
        same_team = t.unsqueeze(0).eq(t.unsqueeze(1))  # (K, K)
        not_self = ~torch.eye(K, dtype=torch.bool, device=device)
        rival_mask = same_team & not_self  # (K, K)
        margins = torch.empty_like(sims_all)
        for k in range(K):
            rm = rival_mask[k]
            if rm.any():
                margins[:, k] = sims_all[:, k] - sims_all[:, rm].max(dim=1).values
            else:
                margins[:, k] = sims_all[:, k]
        return sims_all, margins

    def score_with_bank(
        self,
        crop_embs: torch.Tensor,
        teams: torch.Tensor | None = None,
        champ_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score live crop embeddings against anchored `eff_protos`.

        Returns `(reid_sim, reid_margin)`:
          - If `champ_idx` `(N,)` given with `crop_embs (N, D_id)`: returns `(N,), (N,)`.
          - If `crop_embs (K, D_id)`: returns `(K,), (K,)` matching slots `0..K-1`.
          - If `crop_embs (B, K, D_id)`: returns `(B, K), (B, K)`.
          - Otherwise `crop_embs (N, D_id)`: returns `(N, K), (N, K)`.
        """
        t = self.teams if teams is None else teams
        return self._within_team_sim_margin(
            crop_embs, self.effective_protos(), t, champ_idx=champ_idx
        )

    @torch.no_grad()
    def update(
        self,
        crop_embs: torch.Tensor,
        confs: torch.Tensor,
        coords: torch.Tensor,
        teams: torch.Tensor | None = None,
        *,
        valid_mask: torch.Tensor | None = None,
        coords_in_px: bool = False,
        feat_size: int = FEAT_SIZE,
    ) -> torch.Tensor:
        """Apply strict anti-poisoning update gate and EMA-update eligible champions.

        crop_embs: (K, D_id) live crop embeddings for the frame
        confs:     (K,) visual detector confidence in [0, 1]
        coords:    (K, 2) champion coordinates in Summoner's Rift `[0, 100]` units
                   (or `[0, feat_size)` pixels when `coords_in_px=True`)
        teams:     optional (K,) long in {0, 1}
        returns:   (K,) boolean mask of which champions passed the gate and updated
        """
        device = self.dd_protos.device
        t = self.teams if teams is None else teams.to(device=device, dtype=torch.long)
        e = F.normalize(
            crop_embs.detach().to(device=device, dtype=torch.float32), p=2, dim=-1, eps=1e-6
        )
        c = confs.detach().to(device=device, dtype=torch.float32)
        xy = coords.detach().to(device=device, dtype=torch.float32)
        if coords_in_px:
            xy = xy * (100.0 / float(feat_size))

        K = self.num_champs
        assert e.shape[0] == K and c.shape[0] == K and xy.shape[0] == K

        # 1. Confidence gate
        pass_conf = c >= self.min_conf

        # 2. Isolation gate: nearest other detected champion >= min_iso_dist_u (8.0u)
        present = c >= self.detect_conf_thresh
        if valid_mask is not None:
            vm = valid_mask.detach().to(device=device, dtype=torch.bool)
            present = present & vm
            pass_conf = pass_conf & vm

        dists = torch.cdist(xy.unsqueeze(0), xy.unsqueeze(0)).squeeze(0)  # (K, K)
        eye = torch.eye(K, dtype=torch.bool, device=device)
        other_present = present.unsqueeze(0).expand(K, K) & (~eye)
        # Champions with no other detected champion are trivially isolated
        dists_masked = dists.masked_fill(~other_present, 1e6)
        nearest_dist = dists_masked.min(dim=1).values
        pass_iso = nearest_dist >= self.min_iso_dist_u

        # 3. Identity-confirmation gate strictly against Data Dragon anchor `dd_protos`
        dd_sim, dd_margin = self._within_team_sim_margin(e, self.dd_protos, t)
        pass_id = (dd_sim >= self.min_dd_sim) & (dd_margin >= self.min_dd_margin)

        updated = pass_conf & pass_iso & pass_id
        if updated.any():
            idx = torch.where(updated)[0]
            for i in idx.tolist():
                cnt = int(self.update_counts[i].item())
                if cnt == 0:
                    self.live_protos[i] = e[i]
                else:
                    merged = (
                        self.ema_momentum * self.live_protos[i] + (1.0 - self.ema_momentum) * e[i]
                    )
                    self.live_protos[i] = F.normalize(merged, p=2, dim=-1, eps=1e-6)
                self.update_counts[i] += 1

        return updated


class WorldModelProtoUNet(nn.Module):
    """v4 Universal Minimap Detector with Recurrent Permutation-Equivariant Belief Map."""

    def __init__(self, config: ModelConfigV4 | None = None, tier: str = "small") -> None:
        super().__init__()
        self.config = config if config is not None else get_tier_config_v4(tier)
        c = self.config
        c1, c2, c3 = c.enc_channels
        d1, d2 = c.dec_channels
        nb = c.blocks_per_stage

        # Stride-2 spatial backbone: 256 -> 128 -> 64 -> 32 -> 64 -> 128
        self.stem = nn.Sequential(
            ConvBNSiLU(c.in_channels, c1, k=3, s=2),  # 128x128
            *[ResBlock(c1, c1, stride=1) for _ in range(nb)],
        )
        self.enc2 = nn.Sequential(
            ResBlock(c1, c2, stride=2),  # 64x64
            *[ResBlock(c2, c2, stride=1) for _ in range(nb - 1)],
        )
        self.enc3 = nn.Sequential(
            ResBlock(c2, c3, stride=2),  # 32x32
            *[ResBlock(c3, c3, stride=1) for _ in range(nb - 1)],
        )

        self.dec2 = UpFuse(c3, c2, d1, num_blocks=nb)  # 64x64
        self.dec1 = UpFuse(d1, c1, d2, num_blocks=nb)  # 128x128

        # Dense L2-normalized spatial embedding map
        self.feat_head = nn.Sequential(
            ConvBNSiLU(d2, d2, k=3, s=1),
            nn.Conv2d(d2, c.feat_dim, kernel_size=1, bias=True),
        )
        # Class-agnostic Blue/Red presence/centerness logits
        self.obj_head = nn.Sequential(
            ConvBNSiLU(d2, max(32, d2 // 2), k=3, s=1),
            nn.Conv2d(max(32, d2 // 2), 2, kernel_size=1, bias=True),
        )
        nn.init.constant_(self.obj_head[-1].bias, PRIOR_BIAS)

        # Subpixel refinement offset in [-0.5, 0.5]
        self.offset_head = nn.Sequential(
            ConvBNSiLU(d2, max(32, d2 // 2), k=3, s=1),
            nn.Conv2d(max(32, d2 // 2), 2, kernel_size=1, bias=True),
        )
        nn.init.normal_(self.offset_head[-1].weight, std=1e-3)
        nn.init.zeros_(self.offset_head[-1].bias)

        # Dynamic prototype encoder & built-in GPU crop-ID head
        self.proto_encoder = ProtoEncoder(
            feat_dim=c.feat_dim,
            id_dim=c.id_dim,
            channels=c.proto_channels,
        )
        self.crop_id_head = CropIdHead(
            id_dim=c.id_dim,
            channels=c.crop_channels,
        )

        # Learnable correlation temperature, bias, and team-presence gate
        self.logit_scale = nn.Parameter(torch.tensor(math.log(8.0), dtype=torch.float32))
        self.sim_bias = nn.Parameter(torch.tensor(PRIOR_BIAS, dtype=torch.float32))
        self.team_gate_raw = nn.Parameter(torch.tensor(-0.7, dtype=torch.float32))

        # NEW v4: Permutation-equivariant recurrent spatial world-model map fusion
        self.belief_fusion = BeliefFusionBlock(
            hidden_ch=c.belief_hidden,
            blur_kernel=c.belief_blur_kernel,
            blur_sigma=c.belief_blur_sigma,
        )

    def encode_visual(
        self, x_12ch: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward visual backbone -> (feat_map, obj_logits, offset_xy in [-0.5, 0.5])."""
        s1 = self.stem(x_12ch)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)

        d2 = self.dec2(s3, s2)
        d1 = self.dec1(d2, s1)

        feat = self.feat_head(d1)
        feat_map = F.normalize(feat.float(), p=2, dim=1, eps=1e-6).to(feat.dtype)
        obj_logits = self.obj_head(d1)
        offset_xy = 0.5 * torch.tanh(self.offset_head(d1))
        return feat_map, obj_logits, offset_xy

    def encode_prototypes(
        self,
        proto_crops: torch.Tensor,
        teams: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode `(B, K, 3, 32, 32)` or `(K, 3, 32, 32)` icons -> `(spatial_protos, id_protos)`."""
        if proto_crops.ndim == 4:
            zs, zi = self.proto_encoder(proto_crops, teams)
            return zs, zi
        B, K = proto_crops.shape[:2]
        zs, zi = self.proto_encoder(
            proto_crops.reshape(B * K, 3, self.config.crop_size, self.config.crop_size),
            teams.reshape(B * K),
        )
        return zs.view(B, K, self.config.feat_dim), zi.view(B, K, self.config.id_dim)

    def correlate(
        self,
        feat_map: torch.Tensor,
        obj_logits: torch.Tensor,
        spatial_protos: torch.Tensor,
        teams: torch.Tensor,
    ) -> torch.Tensor:
        """Compute raw visual per-champion heatmap logits `(B, K, H, W)`."""
        B, D, H, W = feat_map.shape
        if spatial_protos.ndim == 2:
            spatial_protos = spatial_protos.unsqueeze(0).expand(B, -1, -1)
        if teams.ndim == 1:
            teams = teams.unsqueeze(0).expand(B, -1)
        K = spatial_protos.shape[1]

        f_flat = feat_map.reshape(B, D, H * W)
        sim = torch.bmm(spatial_protos.to(f_flat.dtype), f_flat).view(B, K, H, W)

        tau = self.logit_scale.exp().clamp(1.0, 25.0).to(sim.dtype)
        bias = self.sim_bias.to(sim.dtype)
        gate = F.softplus(self.team_gate_raw).to(sim.dtype)

        t_idx = teams.view(B, K, 1, 1).expand(B, K, H, W)
        team_k = torch.gather(obj_logits.to(sim.dtype), dim=1, index=t_idx)
        return tau * sim + bias + gate * team_k

    def extract_and_encode_crops(
        self,
        center_frame: torch.Tensor,
        gt_xy_norm: torch.Tensor,
        teams: torch.Tensor,
    ) -> torch.Tensor:
        """Differentiable GPU `grid_sample` + `CropIdHead` during training."""
        B, K, _ = gt_xy_norm.shape
        crops = sample_crops_gpu(
            center_frame,
            gt_xy_norm,
            crop_size=self.config.crop_size,
            crop_span_px=self.config.crop_span_px,
        )
        embs = self.crop_id_head(
            crops.reshape(B * K, 3, self.config.crop_size, self.config.crop_size),
            teams.reshape(B * K),
        )
        return embs.view(B, K, self.config.id_dim)

    def _forward_with_protos(
        self,
        frames: torch.Tensor,
        bg: torch.Tensor,
        spatial_protos: torch.Tensor,
        id_protos: torch.Tensor,
        teams: torch.Tensor,
        prev_belief: torch.Tensor | None = None,
        gt_xy_norm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single-timestep forward reusing pre-encoded prototypes."""
        x, center_frame = pack_temporal_input(frames, bg)
        if x.is_cuda and self.stem[0].conv.weight.is_contiguous(memory_format=torch.channels_last):
            x = x.to(memory_format=torch.channels_last)

        feat_map, obj_logits, offset_xy = self.encode_visual(x)
        vis_hm_logits = self.correlate(feat_map, obj_logits, spatial_protos, teams)
        obj_probs = torch.sigmoid(obj_logits.float()).to(vis_hm_logits.dtype)
        hm_logits, next_belief = self.belief_fusion(vis_hm_logits, prev_belief, obj_probs, teams)

        out: dict[str, torch.Tensor] = {
            "feat_map": feat_map,
            "obj_logits": obj_logits,
            "offset_xy": offset_xy,
            "spatial_protos": spatial_protos,
            "id_protos": id_protos,
            "vis_hm_logits": vis_hm_logits,
            "hm_logits": hm_logits,
            "next_belief": next_belief,
        }
        if gt_xy_norm is not None:
            out["crop_id_embs"] = self.extract_and_encode_crops(center_frame, gt_xy_norm, teams)
        return out

    def forward(
        self,
        frames: torch.Tensor,
        bg: torch.Tensor,
        proto_crops: torch.Tensor,
        teams: torch.Tensor,
        prev_belief: torch.Tensor | None = None,
        gt_xy_norm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Full single-step training/validation forward pass.

        frames:      (B, 3, 3, 256, 256) RGB in [0, 1] (or (B, 3, 256, 256) repeated 3x)
        bg:          (B, 3, 256, 256) or (1, 3, 256, 256) RGB in [0, 1]
        proto_crops: (B, 10, 3, 32, 32) RGB in [0, 1]
        teams:       (B, 10) long in {0, 1}
        prev_belief: optional (B, 10, 128, 128) in [0, 1] (defaults to zeros)
        gt_xy_norm:  optional (B, 10, 2) in [0, 1] top-left coords for GPU CropIdHead
        """
        spatial_protos, id_protos = self.encode_prototypes(proto_crops, teams)
        return self._forward_with_protos(
            frames=frames,
            bg=bg,
            spatial_protos=spatial_protos,
            id_protos=id_protos,
            teams=teams,
            prev_belief=prev_belief,
            gt_xy_norm=gt_xy_norm,
        )

    def forward_rollout(
        self,
        frames_seq: torch.Tensor,
        bg: torch.Tensor,
        proto_crops: torch.Tensor,
        teams: torch.Tensor,
        init_belief: torch.Tensor | None = None,
        gt_xy_norm_seq: torch.Tensor | None = None,
    ) -> list[dict[str, torch.Tensor]]:
        """Run sequential T-step rollout with detached/truncated-BPTT belief passing.

        frames_seq:     (B, T, 3, H, W) raw frame sequence (auto-builds edge-clamped
                        3-frame windows `[I_{t-1}, I_t, I_{t+1}]`)
                        OR (B, T, 3, 3, H, W) pre-packed 3-frame windows per step.
        bg:             (B, 3, H, W) or (1, 3, H, W)
        proto_crops:    (B, K, 3, 32, 32)
        teams:          (B, K) long in {0, 1}
        init_belief:    optional (B, K, 128, 128) prior before t=0 (defaults to zeros)
        gt_xy_norm_seq: optional (B, T, K, 2) in [0, 1] top-left coords per timestep

        Returns list of T output dicts, each containing `vis_hm_logits`, `hm_logits`,
        `next_belief` (detached), `obj_logits`, `offset_xy`, `feat_map`, and optional `crop_id_embs`.
        """
        if frames_seq.ndim == 5:
            B, T, C, H, W = frames_seq.shape
            pre_windowed = False
        elif frames_seq.ndim == 6:
            B, T, _, C, H, W = frames_seq.shape
            pre_windowed = True
        else:
            raise ValueError(
                f"Expected frames_seq shape (B,T,3,H,W) or (B,T,3,3,H,W), got {tuple(frames_seq.shape)}"
            )

        spatial_protos, id_protos = self.encode_prototypes(proto_crops, teams)
        belief = init_belief
        outputs: list[dict[str, torch.Tensor]] = []

        for t in range(T):
            if pre_windowed:
                f_t = frames_seq[:, t]
            else:
                t_prev = max(0, t - 1)
                t_next = min(T - 1, t + 1)
                f_t = torch.stack(
                    [frames_seq[:, t_prev], frames_seq[:, t], frames_seq[:, t_next]],
                    dim=1,
                )
            gt_xy_t = gt_xy_norm_seq[:, t] if gt_xy_norm_seq is not None else None
            out_t = self._forward_with_protos(
                frames=f_t,
                bg=bg,
                spatial_protos=spatial_protos,
                id_protos=id_protos,
                teams=teams,
                prev_belief=belief,
                gt_xy_norm=gt_xy_t,
            )
            # Detached/truncated-BPTT belief passing into next timestep
            belief = out_t["next_belief"]
            outputs.append(out_t)

        return outputs

    @torch.inference_mode()
    def detect_clips_fast(
        self,
        frames: torch.Tensor,
        bg: torch.Tensor,
        spatial_protos: torch.Tensor,
        id_protos: torch.Tensor,
        teams: torch.Tensor,
        *,
        prev_belief: torch.Tensor | None = None,
        sprite_bank: LiveSpriteBank | None = None,
        update_bank: bool = False,
        topk: int = 4,
        nms_kernel: int = 3,
        crop_conf_thresh: float = 0.15,
        reid_weight: float = 0.35,
        dedup_crops: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Pure-GPU end-to-end detection with recurrent belief map & optional LiveSpriteBank.

        If `sprite_bank` is supplied, uses `sprite_bank.effective_protos()` for 5-way
        within-team cosine scoring. When `update_bank=True` (requires `B == 1` streaming
        step), automatically attempts the strict anti-poisoning update using top-1 peaks.

        Returns all v3 keys (`scores`, `reid_sim`, `reid_margin`, `fused_score`,
        `cx_px`, `cy_px`, `x_norm`, `y_norm`, `crop_count`) plus `next_belief`.
        """
        x, center_frame = pack_temporal_input(frames, bg)
        B = x.shape[0]
        device = x.device
        if x.is_cuda:
            x = x.to(memory_format=torch.channels_last)

        if spatial_protos.ndim == 2:
            sp_b = spatial_protos.unsqueeze(0).expand(B, -1, -1)
        else:
            sp_b = spatial_protos

        if sprite_bank is not None:
            eff_id = sprite_bank.effective_protos().to(device=device, dtype=id_protos.dtype)
            id_b = eff_id.unsqueeze(0).expand(B, -1, -1)
        elif id_protos.ndim == 2:
            id_b = id_protos.unsqueeze(0).expand(B, -1, -1)
        else:
            id_b = id_protos

        if teams.ndim == 1:
            t_b = teams.unsqueeze(0).expand(B, -1)
        else:
            t_b = teams
        K = sp_b.shape[1]

        feat_map, obj_logits, offset_xy = self.encode_visual(x)
        vis_hm_logits = self.correlate(feat_map, obj_logits, sp_b, t_b)
        obj_probs = torch.sigmoid(obj_logits.float()).to(vis_hm_logits.dtype)
        hm_logits, next_belief = self.belief_fusion(vis_hm_logits, prev_belief, obj_probs, t_b)

        hm = _nms_2d(torch.sigmoid(hm_logits.float()), kernel=nms_kernel)
        _, _, H, W = hm.shape
        vals, idxs = torch.topk(hm.view(B, K, H * W), k=topk, dim=-1)

        # Subpixel offset gather on GPU
        off_flat = offset_xy.float().view(B, 2, H * W)
        idx_flat = idxs.view(B, K * topk)
        dx = torch.gather(off_flat[:, 0, :], 1, idx_flat).view(B, K, topk)
        dy = torch.gather(off_flat[:, 1, :], 1, idx_flat).view(B, K, topk)
        iy = (idxs // W).float()
        ix = (idxs % W).float()

        cx_px, cy_px = feat_to_px(ix, iy, dx, dy, feat_size=H, map_size=self.config.map_size)
        x_norm = (cx_px / float(self.config.map_size) * 100.0).clamp(0.0, 100.0)
        y_norm = ((1.0 - cy_px / float(self.config.map_size)) * 100.0).clamp(0.0, 100.0)

        cx_01 = ((ix + 0.5 + dx) / float(W)).clamp(0.0, 1.0)
        cy_01 = ((iy + 0.5 + dy) / float(H)).clamp(0.0, 1.0)

        reid_sim = torch.zeros_like(vals)
        reid_margin = torch.zeros_like(vals)
        crop_count = torch.zeros((), dtype=torch.long, device=device)

        # Store top-1 crop embeddings if streaming bank update is requested
        top1_embs: torch.Tensor | None = None
        if sprite_bank is not None and update_bank and B == 1:
            top1_embs = torch.zeros((K, self.config.id_dim), dtype=torch.float32, device=device)

        active = vals >= crop_conf_thresh
        if active.any():
            b_grid = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, topk)
            k_grid = torch.arange(K, device=device).view(1, K, 1).expand(B, K, topk)

            ab = b_grid[active]
            ak = k_grid[active]
            at = t_b[ab, ak]
            axy = torch.stack([cx_01[active], cy_01[active]], dim=-1)

            if dedup_crops:
                # CropIdHead adds a team embedding. Share only within a frame, cell and side.
                acell = (ab * (H * W) + idxs[active]) * 2 + at
                uniq_keys, inv = torch.unique(acell, return_inverse=True)
                M = int(uniq_keys.shape[0])
                first_pos = torch.empty(M, dtype=torch.long, device=device)
                first_pos.scatter_(0, inv, torch.arange(inv.shape[0], device=device))
                ub = ab[first_pos]
                uxy = axy[first_pos]
                ut = at[first_pos]
                crops = sample_crops_flat_gpu(
                    center_frame,
                    ub,
                    uxy,
                    crop_size=self.config.crop_size,
                    crop_span_px=self.config.crop_span_px,
                )
                u_emb = self.crop_id_head(crops, ut).float()
                a_emb = u_emb.index_select(0, inv)
                crop_count = torch.tensor(M, dtype=torch.long, device=device)
            else:
                crops = sample_crops_flat_gpu(
                    center_frame,
                    ab,
                    axy,
                    crop_size=self.config.crop_size,
                    crop_span_px=self.config.crop_span_px,
                )
                a_emb = self.crop_id_head(crops, at).float()
                crop_count = torch.tensor(a_emb.shape[0], dtype=torch.long, device=device)

            id_proto_b = id_b.index_select(0, ab).float()
            sims_all = torch.bmm(id_proto_b, a_emb.unsqueeze(-1)).squeeze(-1)
            self_sim = sims_all.gather(1, ak.unsqueeze(1)).squeeze(1)

            teams_all = t_b.index_select(0, ab)
            same_team = teams_all.eq(at.unsqueeze(1))
            not_self = torch.arange(K, device=device).unsqueeze(0).ne(ak.unsqueeze(1))
            rival_mask = same_team & not_self
            rival_sims = sims_all.masked_fill(~rival_mask, -2.0)
            best_rival = rival_sims.max(dim=1).values
            margin = torch.where(rival_mask.any(dim=1), self_sim - best_rival, self_sim)

            reid_sim[active] = self_sim
            reid_margin[active] = margin

            if top1_embs is not None:
                is_top1 = active[:, :, 0]  # (1, K)
                active_top1_pos = torch.zeros_like(active)
                active_top1_pos[:, :, 0] = is_top1
                flat_mask = active_top1_pos[active]
                top1_embs[ak[flat_mask]] = a_emb[flat_mask]

        if top1_embs is not None and sprite_bank is not None:
            coords_u = torch.stack([x_norm[0, :, 0], y_norm[0, :, 0]], dim=-1)
            sprite_bank.update(top1_embs, vals[0, :, 0], coords_u, teams=t_b[0])

        id_prob = torch.sigmoid(4.0 * reid_margin)
        w = torch.where(active, torch.full_like(vals, reid_weight), torch.zeros_like(vals))
        fused_score = (1.0 - w) * vals + w * id_prob

        return {
            "scores": vals,
            "reid_sim": reid_sim,
            "reid_margin": reid_margin,
            "fused_score": fused_score,
            "cx_px": cx_px,
            "cy_px": cy_px,
            "x_norm": x_norm,
            "y_norm": y_norm,
            "crop_count": crop_count,
            "next_belief": next_belief,
        }


def load_checkpoint_v4(
    path: str | Path,
    device: str | torch.device = "cpu",
    use_fp16: bool = False,
) -> tuple[WorldModelProtoUNet, dict[str, Any]]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    cfg_dict = dict(ckpt["config"])
    for key in ("enc_channels", "dec_channels", "crop_channels", "proto_channels"):
        if key in cfg_dict and isinstance(cfg_dict[key], list):
            cfg_dict[key] = tuple(cfg_dict[key])
    cfg = ModelConfigV4(**cfg_dict)
    model = WorldModelProtoUNet(config=cfg)
    model.load_state_dict(ckpt["model"], strict=True)
    dev = torch.device(device)
    model.to(dev)
    if dev.type == "cuda":
        model.to(memory_format=torch.channels_last)
    if use_fp16 and dev.type == "cuda":
        model.half()
    meta = {k: v for k, v in ckpt.items() if k != "model"}
    return model, meta
