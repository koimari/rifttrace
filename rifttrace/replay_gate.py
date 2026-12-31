from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class GateCalibration:
    n_samples: int
    n_live_core: int
    live_corr_p05: float
    live_corr_p50: float
    live_grad_p05: float
    live_grad_p50: float
    corr_thresh: float
    grad_thresh: float
    dark_mean_thresh: float


class LiveMinimapGate:
    """Fast, self-calibrating gate separating live minimap frames from replays/breaks."""

    def __init__(
        self,
        bg_bgr: np.ndarray,
        *,
        stride: int = 8,
        margin_frac: float = 1.0 / 30.0,
        corr_thresh: float = 0.42,
        grad_thresh: float = 0.18,
        dark_mean_thresh: float = 12.0,
    ) -> None:
        self.stride = int(max(1, stride))
        self.margin_frac = float(margin_frac)
        self.corr_thresh = float(corr_thresh)
        self.grad_thresh = float(grad_thresh)
        self.dark_mean_thresh = float(dark_mean_thresh)
        self.calibration: GateCalibration | None = None

        h0, w0 = bg_bgr.shape[:2]
        self._expected_hw = (h0, w0)
        bg_small = self._subsample_gray(bg_bgr[None, :, :, :])[0]
        hs, ws = bg_small.shape
        margin = max(2, int(round(min(hs, ws) * self.margin_frac)))

        roi_mask = np.ones((hs, ws), dtype=bool)
        roi_mask[:margin, :] = False
        roi_mask[-margin:, :] = False
        roi_mask[:, :margin] = False
        roi_mask[:, -margin:] = False
        self._roi_idx = np.flatnonzero(roi_mask.ravel())

        # Intensity unit vector
        mf = bg_small.ravel()[self._roi_idx].astype(np.float32)
        mf -= mf.mean()
        self._med_unit = (mf / (float(np.linalg.norm(mf)) + 1e-6)).astype(np.float32)
        self._bg_mean_gray = float(bg_small[roi_mask].mean())

        # Structural gradient-magnitude unit vector (L1 |dx|+|dy|, fast & shift-tolerant)
        gx = np.abs(np.diff(bg_small, axis=1, prepend=bg_small[:, :1]))
        gy = np.abs(np.diff(bg_small, axis=0, prepend=bg_small[:1, :]))
        gmag = gx + gy
        gmag_smooth = (
            gmag
            + np.roll(gmag, 1, axis=0)
            + np.roll(gmag, -1, axis=0)
            + np.roll(gmag, 1, axis=1)
            + np.roll(gmag, -1, axis=1)
        ) * 0.2
        gf = gmag_smooth.ravel()[self._roi_idx].astype(np.float32)
        gf -= gf.mean()
        self._med_grad_unit = (gf / (float(np.linalg.norm(gf)) + 1e-6)).astype(np.float32)

    def _subsample_gray(self, batch_bgr: np.ndarray) -> np.ndarray:
        """Convert (B, H, W, 3) uint8 BGR -> (B, hs, ws) float32 luma via strided slicing."""
        s = self.stride
        sub = batch_bgr[:, ::s, ::s, :]
        # Fast BT.601 integer-like weights in float32 (B, G, R)
        return (
            sub[:, :, :, 0].astype(np.float32) * 0.114
            + sub[:, :, :, 1].astype(np.float32) * 0.587
            + sub[:, :, :, 2].astype(np.float32) * 0.299
        )

    def _as_batch(self, frames_bgr: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
        if isinstance(frames_bgr, np.ndarray) and frames_bgr.ndim == 4:
            if frames_bgr.shape[1:3] == self._expected_hw:
                return frames_bgr
            h0, w0 = self._expected_hw
            return np.stack(
                [cv2.resize(f, (w0, h0), interpolation=cv2.INTER_AREA) for f in frames_bgr], axis=0
            )
        h0, w0 = self._expected_hw
        return np.stack(
            [
                f
                if f.shape[:2] == (h0, w0)
                else cv2.resize(f, (w0, h0), interpolation=cv2.INTER_AREA)
                for f in frames_bgr
            ],
            axis=0,
        )

    def score_batch(self, frames_bgr: np.ndarray | Sequence[np.ndarray]) -> dict[str, np.ndarray]:
        """Compute vectorized intensity corr, structural gradient corr, and mean luma."""
        n = len(frames_bgr)
        if n == 0:
            empty = np.empty(0, dtype=np.float32)
            return {"corr": empty, "grad_corr": empty, "edge_dil": empty, "mean_gray": empty}

        batch = self._as_batch(frames_bgr)
        # Process in sub-chunks of 1024 to bound temporary RAM while keeping BLAS saturated
        corr_out = np.empty(n, dtype=np.float32)
        grad_out = np.empty(n, dtype=np.float32)
        mean_out = np.empty(n, dtype=np.float32)

        roi_idx = self._roi_idx
        med_u = self._med_unit
        med_gu = self._med_grad_unit

        step = 1024
        for i0 in range(0, n, step):
            i1 = min(n, i0 + step)
            gray = self._subsample_gray(batch[i0:i1])  # (b, hs, ws)
            b = gray.shape[0]

            # Intensity correlation
            flat = gray.reshape(b, -1)[:, roi_idx]
            means = flat.mean(axis=1, keepdims=True)
            mean_out[i0:i1] = means[:, 0]
            flat -= means
            norms = np.linalg.norm(flat, axis=1) + 1e-6
            corr_out[i0:i1] = (flat @ med_u) / norms

            # Structural L1 gradient-magnitude correlation
            gmag = np.empty_like(gray)
            gmag[:, :, 1:] = np.abs(gray[:, :, 1:] - gray[:, :, :-1])
            gmag[:, :, 0] = 0.0
            gmag[:, 1:, :] += np.abs(gray[:, 1:, :] - gray[:, :-1, :])
            gflat = gmag.reshape(b, -1)[:, roi_idx]
            gflat -= gflat.mean(axis=1, keepdims=True)
            gnorms = np.linalg.norm(gflat, axis=1) + 1e-6
            grad_out[i0:i1] = (gflat @ med_gu) / gnorms

        return {
            "corr": corr_out,
            "grad_corr": grad_out,
            "edge_dil": grad_out,  # backwards-compatible alias
            "mean_gray": mean_out,
        }

    def calibrate(self, sample_frames: np.ndarray | Sequence[np.ndarray]) -> GateCalibration:
        """Calibrate thresholds from a representative sample (~100-200 frames) of the VOD."""
        scores = self.score_batch(sample_frames)
        corr = scores["corr"]
        grad = scores["grad_corr"]
        mean_g = scores["mean_gray"]
        n = int(corr.size)
        if n == 0:
            raise ValueError("Cannot calibrate LiveMinimapGate on empty frame sample.")

        core = (corr >= 0.55) & (grad >= 0.28) & (mean_g >= self.dark_mean_thresh)
        if int(core.sum()) < max(5, int(0.15 * n)):
            joint = 0.5 * corr + 0.5 * grad
            cut = float(np.percentile(joint, 40.0))
            core = (joint >= cut) & (mean_g >= self.dark_mean_thresh)
        if int(core.sum()) < 3:
            core = np.ones(n, dtype=bool)

        lc_p05 = float(np.percentile(corr[core], 5.0))
        lc_p50 = float(np.percentile(corr[core], 50.0))
        lg_p05 = float(np.percentile(grad[core], 5.0))
        lg_p50 = float(np.percentile(grad[core], 50.0))

        corr_t = float(np.clip(lc_p05 - 0.22, 0.35, 0.45))
        grad_t = float(np.clip(lg_p05 - 0.18, 0.15, 0.28))
        dark_t = float(np.clip(self._bg_mean_gray * 0.22, 8.0, 18.0))

        self.corr_thresh = corr_t
        self.grad_thresh = grad_t
        self.dark_mean_thresh = dark_t
        self.calibration = GateCalibration(
            n_samples=n,
            n_live_core=int(core.sum()),
            live_corr_p05=round(lc_p05, 4),
            live_corr_p50=round(lc_p50, 4),
            live_grad_p05=round(lg_p05, 4),
            live_grad_p50=round(lg_p50, 4),
            corr_thresh=round(corr_t, 4),
            grad_thresh=round(grad_t, 4),
            dark_mean_thresh=round(dark_t, 2),
        )
        return self.calibration

    def is_live_batch(self, frames_bgr: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
        """Return boolean array of shape (B,) indicating live minimap frames."""
        scores = self.score_batch(frames_bgr)
        return (
            (scores["mean_gray"] >= self.dark_mean_thresh)
            & (scores["corr"] >= self.corr_thresh)
            & (scores["grad_corr"] >= self.grad_thresh)
        )

    def is_live(self, frame_bgr: np.ndarray) -> bool:
        """Single-frame convenience check."""
        return bool(self.is_live_batch([frame_bgr])[0])


def smooth_live_mask(
    mask: np.ndarray,
    fps: float,
    *,
    min_dead_sec: float = 0.4,
    min_live_sec: float = 0.2,
) -> np.ndarray:
    """Suppress brief 1-2 frame flicker spikes in a boolean live mask."""
    out = np.asarray(mask, dtype=bool).copy()
    n = out.size
    if n < 3:
        return out

    min_dead = max(1, int(round(min_dead_sec * fps)))
    min_live = max(1, int(round(min_live_sec * fps)))

    def _fill_short_runs(arr: np.ndarray, target: bool, max_len: int) -> None:
        if max_len <= 0:
            return
        i = 0
        while i < n:
            if arr[i] == target:
                j = i + 1
                while j < n and arr[j] == target:
                    j += 1
                if (j - i) < max_len and i > 0 and j < n:
                    arr[i:j] = not target
                i = j
            else:
                i += 1

    _fill_short_runs(out, False, min_dead)
    _fill_short_runs(out, True, min_live)
    return out
