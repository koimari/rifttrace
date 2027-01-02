import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .auto_roi import _calibration_frames
from .backbone import (
    DET_SIZE,
    FEAT_SIZE,
    _nms_2d,
    feat_to_px,
    pack_temporal_input,
    sample_crops_flat_gpu,
)
from .fast_decode import iter_minimap_batches
from .model import LiveSpriteBank
from .portraits import build_proto_icons
from .replay_gate import LiveMinimapGate
from .tracking import Cand, _logit

SAMPLE_FPS = 10
DT_FRAMES = 3
NUM_QUERY = 10
BELIEF_DECAY_PER_100MS = 0.85
BELIEF_GAP_RESET_MS = 1000.0
BELIEF_DEAD_THRESH = 0.12


def _chunk_tensors_to_cands(
    scores: np.ndarray,
    reid_sim: np.ndarray,
    reid_margin: np.ndarray,
    fused: np.ndarray,
    cx_px: np.ndarray,
    cy_px: np.ndarray,
    xn: np.ndarray,
    yn: np.ndarray,
    min_cand_conf: float,
) -> list[list[list[Cand]]]:
    """Convert `(B, K, topk)` NumPy arrays into per-frame, per-champion Cand lists."""
    B, K, topk = scores.shape
    out_chunk: list[list[list[Cand]]] = []
    for b in range(B):
        per_champ: list[list[Cand]] = []
        for k in range(K):
            cands: list[Cand] = []
            for m in range(topk):
                conf = float(scores[b, k, m])
                if conf < min_cand_conf:
                    continue
                cands.append(
                    Cand(
                        x=float(xn[b, k, m]),
                        y=float(yn[b, k, m]),
                        cx_px=float(cx_px[b, k, m]),
                        cy_px=float(cy_px[b, k, m]),
                        conf=conf,
                        reid_sim=float(reid_sim[b, k, m]),
                        reid_margin=float(reid_margin[b, k, m]),
                        fused_logit=_logit(float(fused[b, k, m])),
                        peak_index=m,
                    )
                )
            per_champ.append(cands)
        out_chunk.append(per_champ)
    return out_chunk


def _fold_conv_bn_weights(
    conv: torch.nn.Conv2d, bn: torch.nn.BatchNorm2d
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return inference-folded `(weight, bias)` for Conv2d + BatchNorm2d without mutating the module."""
    w = conv.weight.detach().float()
    b = (
        conv.bias.detach().float()
        if conv.bias is not None
        else torch.zeros(w.shape[0], device=w.device, dtype=torch.float32)
    )
    mean = bn.running_mean.detach().float()
    var = bn.running_var.detach().float()
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    inv_std = torch.rsqrt(var + bn.eps)
    scale = gamma * inv_std
    w_fold = w * scale.view(-1, 1, 1, 1)
    b_fold = (b - mean) * scale + beta
    return w_fold.to(conv.weight.dtype).contiguous(), b_fold.to(conv.weight.dtype).contiguous()


class BatchedWorldModelRunner:
    """Fast streaming runner: batched visual backbone + sequential BeliefFusionBlock + batched CropIdHead."""

    def __init__(
        self,
        model: torch.nn.Module,
        is_v4: bool,
        bg_t: torch.Tensor,
        sp_p: torch.Tensor,
        id_p: torch.Tensor,
        teams_t: torch.Tensor,
        device: torch.device,
        *,
        sprite_bank: LiveSpriteBank | None = None,
        topk: int = 4,
        nms_kernel: int = 3,
        crop_conf_thresh: float = 0.15,
        reid_weight: float = 0.35,
        dedup_crops: bool = True,
        sample_fps: float = SAMPLE_FPS,
        belief_decay_per_100ms: float = BELIEF_DECAY_PER_100MS,
        belief_gap_reset_ms: float = BELIEF_GAP_RESET_MS,
        belief_dead_thresh: float = BELIEF_DEAD_THRESH,
    ) -> None:
        self.model = model
        self.is_v4 = is_v4
        self.bg_t = bg_t
        self.sp_p = sp_p
        self.id_p = id_p
        self.teams_t = teams_t.to(device=device, dtype=torch.long)
        self.device = device
        self.sprite_bank = sprite_bank
        self.topk = int(topk)
        self.nms_kernel = int(nms_kernel)
        self.crop_conf_thresh = float(crop_conf_thresh)
        self.reid_weight = float(reid_weight)
        self.dedup_crops = bool(dedup_crops)
        self.sample_fps = float(sample_fps)
        self.belief_decay_per_100ms = float(belief_decay_per_100ms)
        self.belief_gap_reset_ms = float(belief_gap_reset_ms)
        self.belief_dead_thresh = float(belief_dead_thresh)

        self.K = int(sp_p.shape[0])
        self.dtype = bg_t.dtype
        self._zero_bel = torch.zeros(
            (self.K, FEAT_SIZE, FEAT_SIZE), device=device, dtype=self.dtype
        )
        self._t_1 = self.teams_t.unsqueeze(0)
        self._eye_k = torch.eye(self.K, dtype=torch.bool, device=device)
        self._not_self_k = ~self._eye_k
        self._rival_mask_k = (
            self.teams_t.unsqueeze(1).eq(self.teams_t.unsqueeze(0)) & self._not_self_k
        )
        self._has_rival_k = self._rival_mask_k.any(dim=1)
        self._id_p_f = F.normalize(id_p.detach().float(), p=2, dim=-1, eps=1e-6)

        # Precompute folded BeliefFusionBlock weights & team peer indices for zero-overhead micro-loop
        self._bf_ready = False
        if self.is_v4:
            bf = self.model.belief_fusion
            self._bf_w_in, self._bf_b_in = _fold_conv_bn_weights(bf.conv_in, bf.bn_in)
            self._bf_w_dw = bf.dw.weight.detach().to(self.dtype).contiguous()
            self._bf_w_pw, self._bf_b_pw = _fold_conv_bn_weights(bf.pw, bf.bn_mid)
            self._bf_w_head = bf.head.weight.detach().to(self.dtype).contiguous()
            self._bf_b_head = bf.head.bias.detach().to(self.dtype).contiguous()
            self._bf_hidden = int(self._bf_w_dw.shape[0])
            self._bf_gauss_k = (
                bf.gauss_kernel.detach().to(device=device, dtype=self.dtype).contiguous()
            )
            self._bf_pad = int(bf.blur_pad)

            # Fast team peer indexing (for standard 5v5 or any arbitrary 2-team split)
            teams_cpu = self.teams_t.cpu().tolist()
            self._team_groups: list[tuple[torch.Tensor, torch.Tensor, bool]] = []
            for tid in (0, 1):
                idxs = [k for k, t in enumerate(teams_cpu) if t == tid]
                if len(idxs) >= 2:
                    t_idx = torch.tensor(idxs, dtype=torch.long, device=device)
                    # Build peer index matrix (n_t, n_t - 1) for exact leave-one-out max
                    peer_rows = [[j for j in idxs if j != k] for k in idxs]
                    peer_idx = torch.tensor(peer_rows, dtype=torch.long, device=device)
                    self._team_groups.append((t_idx, peer_idx, True))
                elif len(idxs) == 1:
                    t_idx = torch.tensor(idxs, dtype=torch.long, device=device)
                    self._team_groups.append((t_idx, t_idx, False))
            self._is_contiguous_5v5 = teams_cpu == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
            self._bf_fused_buf = torch.empty(
                (self.K, 6, FEAT_SIZE, FEAT_SIZE), device=device, dtype=self.dtype
            )
            self._bf_ar5 = (
                torch.arange(5, device=device).view(5, 1, 1) if self._is_contiguous_5v5 else None
            )
            self._bf_ready = True

        self._bf_graph: torch.cuda.CUDAGraph | None = None
        if self.is_v4 and self.device.type == "cuda":
            self._init_belief_cudagraph()

        self.prev_belief: torch.Tensor | None = None
        self.prev_live_fi: int | None = None

        # Precompute NumPy team peer masks for zero-launch CPU LiveSpriteBank loop
        teams_cpu_np = self.teams_t.cpu().numpy()
        self._rival_mask_np = (teams_cpu_np[:, None] == teams_cpu_np[None, :]) & (
            ~np.eye(self.K, dtype=bool)
        )
        self._has_rival_np = self._rival_mask_np.any(axis=1)
        self._dd_protos_np: np.ndarray | None = None
        self._live_protos_np: np.ndarray | None = None
        self._update_counts_np: np.ndarray | None = None
        if self.sprite_bank is not None:
            self._sync_bank_to_cpu()

    def _bf_step_ops(
        self,
        vis_i: torch.Tensor,
        ovis_i: torch.Tensor,
        obj_i: torch.Tensor,
        prev_b: torch.Tensor,
        decay_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact branchless single-step BeliefFusionBlock with ping-pong state."""
        K = self.K
        bel = prev_b * decay_t
        bel_blur = F.conv2d(bel.unsqueeze(1), self._bf_gauss_k, padding=self._bf_pad).squeeze(1)
        if self._is_contiguous_5v5:
            other_bel = torch.empty_like(bel_blur)
            ar5 = self._bf_ar5
            v2, i2 = torch.topk(bel_blur[:5], k=2, dim=0)
            other_bel[:5] = torch.where(ar5.eq(i2[0:1]), v2[1:2], v2[0:1])
            v2, i2 = torch.topk(bel_blur[5:], k=2, dim=0)
            other_bel[5:] = torch.where(ar5.eq(i2[0:1]), v2[1:2], v2[0:1])
        else:
            other_bel = torch.zeros_like(bel_blur)
            for t_idx, _, has_peer in self._team_groups:
                if has_peer:
                    tt = bel_blur.index_select(0, t_idx)
                    v2, i2 = torch.topk(tt, k=2, dim=0)
                    n_t = int(t_idx.numel())
                    ch = torch.arange(n_t, device=self.device).view(n_t, 1, 1)
                    other_bel.index_copy_(0, t_idx, torch.where(ch.eq(i2[0:1]), v2[1:2], v2[0:1]))

        fused_buf = self._bf_fused_buf
        fused_buf[:, 0] = vis_i
        fused_buf[:, 1] = bel
        fused_buf[:, 2] = bel_blur
        fused_buf[:, 3] = ovis_i
        fused_buf[:, 4] = other_bel
        fused_buf[:, 5] = obj_i

        h = F.silu(F.conv2d(fused_buf, self._bf_w_in, self._bf_b_in), inplace=True)
        h = F.conv2d(h, self._bf_w_dw, None, padding=1, groups=self._bf_hidden)
        h = F.silu(F.conv2d(h, self._bf_w_pw, self._bf_b_pw), inplace=True)
        delta = F.conv2d(h, self._bf_w_head, self._bf_b_head).squeeze(1)

        hm_i = vis_i + delta
        nb_i = torch.sigmoid(hm_i.float()).to(self.dtype)
        top1_conf = nb_i.amax(dim=(-2, -1))
        dead_mask = (top1_conf < self.belief_dead_thresh).view(K, 1, 1)
        next_b = torch.where(dead_mask, self._zero_bel, nb_i)
        return hm_i, next_b

    def _init_belief_cudagraph(self) -> None:
        """Capture 1-step BeliefFusionBlock into a CUDA Graph (one GPU launch per frame!)."""
        K, H, W = self.K, FEAT_SIZE, FEAT_SIZE
        dev, dt = self.device, self.dtype
        self._cg_vis = torch.zeros((K, H, W), device=dev, dtype=dt)
        self._cg_ovis = torch.zeros((K, H, W), device=dev, dtype=dt)
        self._cg_obj = torch.zeros((K, H, W), device=dev, dtype=dt)
        self._cg_prev = torch.zeros((K, H, W), device=dev, dtype=dt)
        self._cg_decay = torch.zeros((1, 1, 1), device=dev, dtype=dt)
        self._cg_hm_out = torch.empty((K, H, W), device=dev, dtype=dt)

        s = torch.cuda.Stream(device=dev)
        s.wait_stream(torch.cuda.current_stream(device=dev))
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                hm_i, nb_i = self._bf_step_ops(
                    self._cg_vis, self._cg_ovis, self._cg_obj, self._cg_prev, self._cg_decay
                )
                self._cg_hm_out.copy_(hm_i)
                self._cg_prev.copy_(nb_i)
        torch.cuda.current_stream(device=dev).wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s), torch.no_grad():
            hm_i, nb_i = self._bf_step_ops(
                self._cg_vis, self._cg_ovis, self._cg_obj, self._cg_prev, self._cg_decay
            )
            self._cg_hm_out.copy_(hm_i)
            self._cg_prev.copy_(nb_i)
        self._cg_prev.zero_()
        self._bf_graph = g

    def _sync_bank_to_cpu(self) -> None:
        bank = self.sprite_bank
        if bank is None:
            return
        self._dd_protos_np = bank.dd_protos.detach().cpu().numpy().astype(np.float32, copy=True)
        self._live_protos_np = bank.live_protos.detach().cpu().numpy().astype(np.float32, copy=True)
        self._update_counts_np = (
            bank.update_counts.detach().cpu().numpy().astype(np.int64, copy=True)
        )

    def _sync_bank_to_gpu(self) -> None:
        bank = self.sprite_bank
        if bank is None or self._live_protos_np is None or self._update_counts_np is None:
            return
        bank.live_protos.copy_(
            torch.from_numpy(self._live_protos_np).to(
                bank.live_protos.device, dtype=bank.live_protos.dtype
            )
        )
        bank.update_counts.copy_(
            torch.from_numpy(self._update_counts_np).to(
                bank.update_counts.device, dtype=bank.update_counts.dtype
            )
        )

    def reset_state(self, reset_bank: bool = False) -> None:
        self.prev_belief = None
        self.prev_live_fi = None
        if self._bf_graph is not None:
            self._cg_prev.zero_()
        if reset_bank and self.sprite_bank is not None:
            self.sprite_bank.reset(self.id_p.float(), self.teams_t)
            self._sync_bank_to_cpu()

    def _bank_loop_cpu_exact(
        self,
        a_emb_np: np.ndarray,
        ab_np: np.ndarray,
        ak_np: np.ndarray,
        top1_embs_np: np.ndarray,
        confs_top1_np: np.ndarray,
        coords_u_np: np.ndarray,
        *,
        update_bank: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact streaming-order LiveSpriteBank scoring & update in NumPy (zero CUDA launch overhead)."""
        bank = self.sprite_bank
        assert (
            bank is not None
            and self._dd_protos_np is not None
            and self._live_protos_np is not None
            and self._update_counts_np is not None
        )

        B = confs_top1_np.shape[0]
        K = self.K
        N_act = a_emb_np.shape[0]
        sim_out = np.empty(N_act, dtype=np.float32)
        mar_out = np.empty(N_act, dtype=np.float32)

        dd = self._dd_protos_np
        live = self._live_protos_np
        cnts = self._update_counts_np
        rival_k = self._rival_mask_np
        has_rival_k = self._has_rival_np
        eye_k = np.eye(K, dtype=bool)

        alpha_max = bank.alpha_max
        alpha_ramp = bank.alpha_ramp_updates
        mom = bank.ema_momentum
        min_conf = bank.min_conf
        det_conf = bank.detect_conf_thresh
        min_iso = bank.min_iso_dist_u
        min_dd_sim = bank.min_dd_sim
        min_dd_mar = bank.min_dd_margin

        # Precompute per-frame start/end offsets into sorted active arrays (ab_np is non-decreasing)
        frame_bounds = np.searchsorted(ab_np, np.arange(B + 1))

        # Precompute batch-wise anti-poisoning checks when update_bank is True
        if update_bank:
            norms = np.linalg.norm(top1_embs_np, axis=-1, keepdims=True)
            e_top1 = top1_embs_np / np.maximum(norms, 1e-6)  # (B, K, D)
            pass_conf_all = confs_top1_np >= min_conf
            present_all = confs_top1_np >= det_conf
            # Pairwise distances (B, K, K)
            diff = coords_u_np[:, :, None, :] - coords_u_np[:, None, :, :]
            dists = np.sqrt(np.sum(diff * diff, axis=-1))
            other_present = present_all[:, None, :] & (~eye_k[None, :, :])
            dists_masked = np.where(other_present, dists, 1e6)
            pass_iso_all = dists_masked.min(axis=-1) >= min_iso
            # DD anchor check (B, K, K)
            dd_sims_all = np.einsum("bkd,jd->bkj", e_top1, dd)
            dd_self = np.diagonal(dd_sims_all, axis1=1, axis2=2)
            dd_rivals = np.where(rival_k[None, :, :], dd_sims_all, -2.0).max(axis=-1)
            dd_mar = np.where(has_rival_k[None, :], dd_self - dd_rivals, dd_self)
            updated_all = (
                pass_conf_all & pass_iso_all & (dd_self >= min_dd_sim) & (dd_mar >= min_dd_mar)
            )

        # Normalize a_emb once
        if N_act > 0:
            en = np.linalg.norm(a_emb_np, axis=-1, keepdims=True)
            a_emb_n = a_emb_np / np.maximum(en, 1e-6)
        else:
            a_emb_n = a_emb_np

        for i in range(B):
            s = int(frame_bounds[i])
            e = int(frame_bounds[i + 1])
            if e > s:
                a = np.clip(alpha_max * (cnts.astype(np.float32) / alpha_ramp), 0.0, alpha_max)[
                    :, None
                ]
                eff = (1.0 - a) * dd + a * live
                eff /= np.maximum(np.linalg.norm(eff, axis=-1, keepdims=True), 1e-6)

                emb_i = a_emb_n[s:e]
                ak_i = ak_np[s:e]
                sims_i = emb_i @ eff.T  # (n_i, K)
                self_s = sims_i[np.arange(e - s), ak_i]
                rm_i = rival_k[ak_i]
                best_r = np.where(rm_i, sims_i, -2.0).max(axis=1)
                mar_s = np.where(has_rival_k[ak_i], self_s - best_r, self_s)
                sim_out[s:e] = self_s
                mar_out[s:e] = mar_s

            if update_bank:
                u_mask = updated_all[i]
                if np.any(u_mask):
                    u_idx = np.nonzero(u_mask)[0]
                    for k in u_idx:
                        if cnts[k] == 0:
                            live[k] = e_top1[i, k]
                        else:
                            merged = mom * live[k] + (1.0 - mom) * e_top1[i, k]
                            live[k] = merged / max(float(np.linalg.norm(merged)), 1e-6)
                        cnts[k] += 1

        self._sync_bank_to_gpu()
        return sim_out, mar_out

    @torch.inference_mode()
    def _fast_bank_update_inplace(
        self,
        emb: torch.Tensor,
        confs: torch.Tensor,
        coords_u: torch.Tensor,
    ) -> None:
        """Vectorized zero-sync anti-poisoning update matching `LiveSpriteBank.update` exactly."""
        bank = self.sprite_bank
        if bank is None:
            return
        # emb: (K, D) float32 L2-normalized (or zeros where inactive)
        e = F.normalize(emb, p=2, dim=-1, eps=1e-6)
        c = confs  # (K,) float32

        pass_conf = c >= bank.min_conf
        present = c >= bank.detect_conf_thresh
        dists = torch.cdist(coords_u.unsqueeze(0), coords_u.unsqueeze(0)).squeeze(0)
        other_present = present.unsqueeze(0).expand(self.K, self.K) & self._not_self_k
        nearest_dist = dists.masked_fill(~other_present, 1e6).min(dim=1).values
        pass_iso = nearest_dist >= bank.min_iso_dist_u

        sims_all = e @ bank.dd_protos.T  # (K, K)
        dd_sim = sims_all.diagonal()
        best_rival = sims_all.masked_fill(~self._rival_mask_k, -2.0).max(dim=1).values
        dd_margin = torch.where(self._has_rival_k, dd_sim - best_rival, dd_sim)
        pass_id = (dd_sim >= bank.min_dd_sim) & (dd_margin >= bank.min_dd_margin)

        updated = pass_conf & pass_iso & pass_id  # (K,) bool
        is_first = bank.update_counts.eq(0)
        mom = bank.ema_momentum
        merged = F.normalize(mom * bank.live_protos + (1.0 - mom) * e, p=2, dim=-1, eps=1e-6)
        candidate = torch.where(is_first.unsqueeze(-1), e, merged)
        bank.live_protos.copy_(torch.where(updated.unsqueeze(-1), candidate, bank.live_protos))
        bank.update_counts.add_(updated.long())

    @torch.inference_mode()
    def process_chunk(
        self,
        frames_chunk: torch.Tensor,
        live_fis_chunk: list[int],
        *,
        update_bank: bool = True,
        timings: dict[str, float] | None = None,
        sync_for_timing: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Process a chunk of `B` live 3-frame clips `(B, 3, 3, 256, 256)` on GPU."""
        B = int(frames_chunk.shape[0])
        K = self.K
        device = self.device
        do_sync = sync_for_timing and device.type == "cuda"

        # ── Phase A: Batched visual backbone + correlation ────────────────────
        t0 = time.perf_counter()
        x, center_frame = pack_temporal_input(frames_chunk, self.bg_t)
        if x.is_cuda:
            x = x.to(memory_format=torch.channels_last)
        sp_b = self.sp_p.unsqueeze(0).expand(B, -1, -1)
        t_b = self._t_1.expand(B, -1)

        feat_map, obj_logits, offset_xy = self.model.encode_visual(x)
        del x
        vis_hm_logits = self.model.correlate(feat_map, obj_logits, sp_b, t_b)
        del feat_map
        obj_probs = torch.sigmoid(obj_logits.float()).to(vis_hm_logits.dtype)
        del obj_logits
        if do_sync:
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        # ── Phase B: Sequential BeliefFusionBlock micro-loop (folded Conv+BN) ─
        if self.is_v4:
            # Precompute ALL visual-only channels for the entire chunk B in ONE GPU pass
            vis_probs_all = torch.sigmoid(vis_hm_logits.float()).to(self.dtype)
            # Same-team max other visual probability (batched over B)
            other_vis_all = torch.empty_like(vis_probs_all)
            if self._is_contiguous_5v5:
                for sl in (slice(0, 5), slice(5, 10)):
                    vt = vis_probs_all[:, sl]  # (B, 5, H, W)
                    top2_v, top2_i = torch.topk(vt, k=2, dim=1)
                    ch = torch.arange(5, device=device).view(1, 5, 1, 1)
                    other_vis_all[:, sl] = torch.where(
                        ch.eq(top2_i[:, 0:1]), top2_v[:, 1:2], top2_v[:, 0:1]
                    )
            else:
                other_vis_all.zero_()
                for t_idx, peer_idx, has_peer in self._team_groups:
                    if has_peer:
                        vt = vis_probs_all.index_select(1, t_idx)
                        top2_v, top2_i = torch.topk(vt, k=2, dim=1)
                        n_t = int(t_idx.numel())
                        ch = torch.arange(n_t, device=device).view(1, n_t, 1, 1)
                        ov = torch.where(ch.eq(top2_i[:, 0:1]), top2_v[:, 1:2], top2_v[:, 0:1])
                        other_vis_all.index_copy_(1, t_idx, ov)
            del vis_probs_all

            # Gather own-team objectness probability for entire chunk B once
            H_f, W_f = obj_probs.shape[2], obj_probs.shape[3]
            t_idx_b = self._t_1.view(1, K, 1, 1).expand(B, K, H_f, W_f)
            own_obj_all = torch.gather(obj_probs.to(self.dtype), dim=1, index=t_idx_b)
            del obj_probs

            hm_logits_all = torch.empty_like(vis_hm_logits)
            prev_fi = self.prev_live_fi
            gap_reset_ms = self.belief_gap_reset_ms
            decay_base = self.belief_decay_per_100ms
            ms_per_fi = 1000.0 / self.sample_fps

            decays_list: list[float] = []
            for i in range(B):
                c_fi = live_fis_chunk[i]
                if prev_fi is None:
                    decays_list.append(0.0)
                else:
                    dt_ms = (c_fi - prev_fi) * ms_per_fi
                    if dt_ms > gap_reset_ms or dt_ms < 0:
                        decays_list.append(0.0)
                    else:
                        decays_list.append(decay_base ** (dt_ms / 100.0))
                prev_fi = c_fi
            self.prev_live_fi = prev_fi
            decays_gpu = torch.tensor(decays_list, device=device, dtype=self.dtype).view(B, 1, 1, 1)

            if self._bf_graph is not None:
                cg_vis = self._cg_vis
                cg_ovis = self._cg_ovis
                cg_obj = self._cg_obj
                cg_decay = self._cg_decay
                cg_hm = self._cg_hm_out
                bf_graph = self._bf_graph
                for i in range(B):
                    cg_vis.copy_(vis_hm_logits[i])
                    cg_ovis.copy_(other_vis_all[i])
                    cg_obj.copy_(own_obj_all[i])
                    cg_decay.copy_(decays_gpu[i])
                    bf_graph.replay()
                    hm_logits_all[i].copy_(cg_hm)
            else:
                prev_b = self.prev_belief if self.prev_belief is not None else self._zero_bel
                for i in range(B):
                    hm_i, prev_b = self._bf_step_ops(
                        vis_hm_logits[i], other_vis_all[i], own_obj_all[i], prev_b, decays_gpu[i]
                    )
                    hm_logits_all[i] = hm_i
                self.prev_belief = prev_b

            del vis_hm_logits, other_vis_all, own_obj_all
        else:
            hm_logits_all = vis_hm_logits
            del obj_probs
        if do_sync:
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        # ── Phase C: Batched NMS + Top-K + CropIdHead + LiveSpriteBank ────────
        hm = _nms_2d(torch.sigmoid(hm_logits_all.float()), kernel=self.nms_kernel)
        del hm_logits_all
        _, _, H, W = hm.shape
        vals, idxs = torch.topk(hm.view(B, K, H * W), k=self.topk, dim=-1)
        del hm

        off_flat = offset_xy.float().view(B, 2, H * W)
        idx_flat = idxs.view(B, K * self.topk)
        dx = torch.gather(off_flat[:, 0, :], 1, idx_flat).view(B, K, self.topk)
        dy = torch.gather(off_flat[:, 1, :], 1, idx_flat).view(B, K, self.topk)
        del offset_xy, off_flat
        iy = (idxs // W).float()
        ix = (idxs % W).float()

        map_size = float(self.model.config.map_size)
        cx_px, cy_px = feat_to_px(ix, iy, dx, dy, feat_size=H, map_size=self.model.config.map_size)
        x_norm = (cx_px / map_size * 100.0).clamp(0.0, 100.0)
        y_norm = ((1.0 - cy_px / map_size) * 100.0).clamp(0.0, 100.0)
        cx_01 = ((ix + 0.5 + dx) / float(W)).clamp(0.0, 1.0)
        cy_01 = ((iy + 0.5 + dy) / float(H)).clamp(0.0, 1.0)

        reid_sim = torch.zeros_like(vals)
        reid_margin = torch.zeros_like(vals)
        crop_count = 0

        active = vals >= self.crop_conf_thresh
        active_any = bool(active.any().item())
        if active_any:
            b_grid = torch.arange(B, device=device).view(B, 1, 1).expand(B, K, self.topk)
            k_grid = torch.arange(K, device=device).view(1, K, 1).expand(B, K, self.topk)

            ab = b_grid[active]
            ak = k_grid[active]
            at = t_b[ab, ak]
            axy = torch.stack([cx_01[active], cy_01[active]], dim=-1)

            if self.dedup_crops:
                # CropIdHead adds a team embedding. Share only within a frame, cell and side.
                acell = (ab * (H * W) + idxs[active]) * 2 + at
                uniq_keys, inv = torch.unique(acell, return_inverse=True)
                M = int(uniq_keys.shape[0])
                first_pos = torch.empty(M, dtype=torch.long, device=device)
                first_pos.scatter_(0, inv, torch.arange(inv.shape[0], device=device))
                crops = sample_crops_flat_gpu(
                    center_frame,
                    ab[first_pos],
                    axy[first_pos],
                    crop_size=self.model.config.crop_size,
                    crop_span_px=self.model.config.crop_span_px,
                )
                u_emb = self.model.crop_id_head(crops, at[first_pos]).float()
                a_emb = u_emb.index_select(0, inv)
                crop_count = M
            else:
                crops = sample_crops_flat_gpu(
                    center_frame,
                    ab,
                    axy,
                    crop_size=self.model.config.crop_size,
                    crop_span_px=self.model.config.crop_span_px,
                )
                a_emb = self.model.crop_id_head(crops, at).float()
                crop_count = int(a_emb.shape[0])

            # Split CropIdHead timing vs sequential LiveSpriteBank loop
            if do_sync:
                torch.cuda.synchronize()
            t_cid_done = time.perf_counter()

            if self.sprite_bank is None:
                # Pure batched scoring against fixed Data Dragon prototypes
                sims_all = a_emb @ self._id_p_f.T  # (N_act, K)
                self_sim = sims_all.gather(1, ak.unsqueeze(1)).squeeze(1)
                rm = self._rival_mask_k.index_select(0, ak)
                best_rival = sims_all.masked_fill(~rm, -2.0).max(dim=1).values
                margin = torch.where(
                    self._has_rival_k.index_select(0, ak), self_sim - best_rival, self_sim
                )
                reid_sim[active] = self_sim
                reid_margin[active] = margin
            else:
                # Exact streaming order in zero-launch NumPy (avoids ~25 CUDA launches/frame!)
                top1_embs_all = torch.zeros(
                    (B, K, self.model.config.id_dim), dtype=torch.float32, device=device
                )
                active_top1_pos = torch.zeros_like(active)
                active_top1_pos[:, :, 0] = active[:, :, 0]
                top1_flat_mask = active_top1_pos[active]
                top1_embs_all[ab[top1_flat_mask], ak[top1_flat_mask]] = a_emb[top1_flat_mask]

                a_emb_np = a_emb.cpu().numpy()
                ab_np = ab.cpu().numpy()
                ak_np = ak.cpu().numpy()
                top1_embs_np = top1_embs_all.cpu().numpy()
                confs_top1_np = vals[:, :, 0].cpu().numpy()
                coords_u_np = torch.stack([x_norm[:, :, 0], y_norm[:, :, 0]], dim=-1).cpu().numpy()

                sim_np, mar_np = self._bank_loop_cpu_exact(
                    a_emb_np,
                    ab_np,
                    ak_np,
                    top1_embs_np,
                    confs_top1_np,
                    coords_u_np,
                    update_bank=update_bank,
                )
                reid_sim[active] = torch.from_numpy(sim_np).to(device)
                reid_margin[active] = torch.from_numpy(mar_np).to(device)

        elif self.sprite_bank is not None and update_bank:
            t_cid_done = time.perf_counter()
            coords_u_all = torch.stack([x_norm[:, :, 0], y_norm[:, :, 0]], dim=-1)
            zeros_emb = torch.zeros(
                (K, self.model.config.id_dim), dtype=torch.float32, device=device
            )
            for i in range(B):
                self._fast_bank_update_inplace(zeros_emb, vals[i, :, 0], coords_u_all[i])
        else:
            t_cid_done = time.perf_counter()

        id_prob = torch.sigmoid(4.0 * reid_margin)
        w = torch.where(active, torch.full_like(vals, self.reid_weight), torch.zeros_like(vals))
        fused_score = (1.0 - w) * vals + w * id_prob

        if do_sync:
            torch.cuda.synchronize()
        t3 = time.perf_counter()

        if timings is not None:
            timings["backbone"] = timings.get("backbone", 0.0) + (t1 - t0)
            timings["belief_loop"] = timings.get("belief_loop", 0.0) + (t2 - t1)
            timings["crop_id_net"] = timings.get("crop_id_net", 0.0) + (t_cid_done - t2)
            timings["bank_loop"] = timings.get("bank_loop", 0.0) + (t3 - t_cid_done)
            timings["crop_id"] = timings.get("crop_id", 0.0) + (t3 - t2)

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
        }


def _calibrate_gate(
    vod_path: Path,
    roi: dict[str, int],
    start_s: float,
    end_s: float,
    bg_bgr_260: np.ndarray,
    *,
    exclude=(),
) -> LiveMinimapGate:
    gate = LiveMinimapGate(bg_bgr_260)
    cal_cap = cv2.VideoCapture(str(vod_path))
    cal_samples: list[np.ndarray] = []
    try:
        fractions = np.linspace(0.05, 0.95, 100)
        for frm in _calibration_frames(cal_cap, fractions, exclude, start_s, end_s):
            crop = frm[roi["y"] : roi["y"] + roi["h"], roi["x"] : roi["x"] + roi["w"]]
            if crop.size == 0:
                continue
            cal_samples.append(cv2.resize(crop, (260, 260), interpolation=cv2.INTER_AREA))
    finally:
        cal_cap.release()
    gate.calibrate(cal_samples)
    return gate


@torch.inference_mode()
def extract_candidates(
    model,
    is_v4,
    device,
    vod_path,
    roster_players,
    roi,
    start_s,
    end_s,
    bg_bgr_260,
    *,
    sid="video",
    use_bank=True,
    batch_size=64,
    topk=4,
    crop_conf_thresh=0.15,
    reid_weight=0.35,
    sync_for_timing=False,
    exclude=(),
    include_edges=False,
):
    """Extract peaks outside the given half-open intervals in absolute video seconds."""
    teams_np = np.array(
        [0 if p["participant_id"] <= 5 else 1 for p in roster_players], dtype=np.int64
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    bg_rgb_256 = cv2.cvtColor(
        cv2.resize(bg_bgr_260, (DET_SIZE, DET_SIZE), interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2RGB,
    )
    bg_t = torch.from_numpy(bg_rgb_256.transpose(2, 0, 1)).unsqueeze(0).to(
        device=device, dtype=dtype
    ) * (1.0 / 255.0)
    protos_t = torch.from_numpy(build_proto_icons(roster_players)).to(device=device, dtype=dtype)
    teams_t = torch.from_numpy(teams_np).to(device=device, dtype=torch.long)
    sp_p, id_p = model.encode_prototypes(protos_t, teams_t)

    sprite_bank = LiveSpriteBank(id_p.float(), teams_t) if use_bank else None
    runner = BatchedWorldModelRunner(
        model,
        is_v4,
        bg_t,
        sp_p,
        id_p,
        teams_t,
        device,
        sprite_bank=sprite_bank,
        topk=topk,
        crop_conf_thresh=crop_conf_thresh,
        reid_weight=reid_weight,
        dedup_crops=True,
        sample_fps=SAMPLE_FPS,
    )

    gate = _calibrate_gate(vod_path, roi, start_s, end_s, bg_bgr_260, exclude=exclude)

    t_pipe = time.perf_counter()
    ring: deque[tuple[int, torch.Tensor, bool]] = deque(maxlen=2 * DT_FRAMES + 1)
    # Padding fails the live-neighbor check, so the real center supplies
    # its own missing context, just as it does at a marked replay.
    padding = (-1, bg_t[0], False)
    if include_edges:
        ring.extend([padding] * DT_FRAMES)
    live_fis: list[int] = []
    chunks = []
    total_frames_decoded = 0
    total_live_frames = 0
    total_crops = 0
    next_log = 5000

    timings: dict[str, float] = {
        "decode_wait": 0.0,
        "gate": 0.0,
        "upload": 0.0,
        "backbone": 0.0,
        "belief_loop": 0.0,
        "crop_id": 0.0,
        "to_cpu_cands": 0.0,
    }

    batch_iter = iter_minimap_batches(
        vod_path,
        roi,
        target_fps=SAMPLE_FPS,
        batch_size=batch_size,
        start_s=start_s,
        end_s=end_s,
        out_size=260,
        backend="auto",
    )

    def decoded_batches():
        nonlocal total_frames_decoded
        while True:
            td0 = time.perf_counter()
            try:
                fis, _, batch_bgr = next(batch_iter)
            except StopIteration:
                timings["decode_wait"] += time.perf_counter() - td0
                break
            timings["decode_wait"] += time.perf_counter() - td0

            tg0 = time.perf_counter()
            is_live = gate.is_live_batch(batch_bgr)
            if exclude:
                # Use the export clock to avoid floating-point drift at replay boundaries.
                seconds = (round(start_s * 1000) + np.asarray(fis) * 100) / 1000
                for lo, hi in exclude:
                    is_live &= ~((seconds >= lo) & (seconds < hi))
            timings["gate"] += time.perf_counter() - tg0

            n_b = len(fis)
            total_frames_decoded += n_b

            tu0 = time.perf_counter()
            if isinstance(batch_bgr, np.ndarray):
                raw_np = batch_bgr
            else:
                raw_np = np.stack(batch_bgr, axis=0)
            batch_u8 = torch.from_numpy(raw_np).to(
                device, non_blocking=True
            )  # (N, 260, 260, 3) uint8 BGR
            batch_f = batch_u8.flip(-1).permute(0, 3, 1, 2).float()
            if batch_f.shape[-2] != DET_SIZE or batch_f.shape[-1] != DET_SIZE:
                batch_f = F.interpolate(batch_f, size=(DET_SIZE, DET_SIZE), mode="area")
            batch_gpu = (batch_f.half() if device.type == "cuda" else batch_f) * (1.0 / 255.0)
            timings["upload"] += time.perf_counter() - tu0
            yield zip(fis, batch_gpu, is_live, strict=True)

        if include_edges:
            # Flush trailing centers without advancing the decoder clock.
            yield [padding] * DT_FRAMES

    for samples in decoded_batches():
        chunk_clips: list[torch.Tensor] = []
        chunk_fis: list[int] = []
        for fi, image, live_ok in samples:
            ring.append((int(fi), image, bool(live_ok)))
            if len(ring) != 2 * DT_FRAMES + 1:
                continue
            c_fi, c_t, c_live = ring[DT_FRAMES]
            if not c_live:
                continue
            # A short cut can sit between two live endpoints. Only use
            # neighbors connected to the center by consecutive live frames.
            past = all(
                ring[DT_FRAMES - d][2] and ring[DT_FRAMES - d][0] == c_fi - d
                for d in range(1, DT_FRAMES + 1)
            )
            future = all(
                ring[DT_FRAMES + d][2] and ring[DT_FRAMES + d][0] == c_fi + d
                for d in range(1, DT_FRAMES + 1)
            )
            f0 = ring[0][1] if past else c_t
            f2 = ring[-1][1] if future else c_t
            chunk_clips.append(torch.stack([f0, c_t, f2], dim=0))
            chunk_fis.append(c_fi)

        if chunk_clips:
            frames_chunk = torch.stack(chunk_clips, dim=0)
            res = runner.process_chunk(
                frames_chunk,
                chunk_fis,
                update_bank=(sprite_bank is not None),
                timings=timings,
                sync_for_timing=sync_for_timing,
            )
            tc0 = time.perf_counter()
            scores_np = res["scores"].cpu().numpy()
            reid_sim_np = res["reid_sim"].cpu().numpy()
            reid_margin_np = res["reid_margin"].cpu().numpy()
            fused_np = res["fused_score"].cpu().numpy()
            cx_np = res["cx_px"].cpu().numpy()
            cy_np = res["cy_px"].cpu().numpy()
            xn_np = res["x_norm"].cpu().numpy()
            yn_np = res["y_norm"].cpu().numpy()
            chunks.append(
                np.stack(
                    (scores_np, reid_sim_np, reid_margin_np, fused_np, cx_np, cy_np, xn_np, yn_np),
                    axis=0,
                ).astype(np.float32)
            )
            timings["to_cpu_cands"] += time.perf_counter() - tc0

            live_fis.extend(chunk_fis)
            total_live_frames += len(chunk_fis)
            total_crops += int(res["crop_count"])

        if total_live_frames >= next_log:
            el = time.perf_counter() - t_pipe
            print(
                f"  [{sid}] {total_live_frames} live frames ({total_live_frames / max(1e-3, el):.1f} e2e fps)",
                flush=True,
            )
            next_log += 5000

    decode_gpu_s = time.perf_counter() - t_pipe
    gpu_only_s = timings["backbone"] + timings["belief_loop"] + timings["crop_id"]

    if not chunks:
        raise ValueError("No live minimap frames were found")
    return (
        np.concatenate(chunks, axis=1),
        live_fis,
        total_frames_decoded,
        total_crops,
        timings,
        sprite_bank,
        decode_gpu_s,
        gpu_only_s,
    )
