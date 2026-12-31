"""Score pre-aligned arrays. An absent prediction stays in the denominator."""

import numpy as np


def score(predicted, reference, eligible, radius=450.0):
    """Arrays have shape [time, champion, 2]. The mask has shape [time, champion]."""
    xy, target = np.asarray(predicted, float), np.asarray(reference, float)
    mask = np.asarray(eligible, bool)
    if xy.shape != target.shape or xy.shape != mask.shape + (2,) or mask.ndim != 2:
        raise ValueError("Check timestamp, champion and coordinate dimensions")
    if not np.isfinite(target[mask]).all():
        raise ValueError("Eligible reference positions must be finite")
    if not mask.any():
        raise ValueError("No eligible samples")
    valid = mask & np.isfinite(xy).all(-1)
    hit = valid & (np.linalg.norm(xy - target, axis=-1) <= radius)
    near = np.linalg.norm(xy[:, :, None, :] - target[:, None, :, :], axis=-1) <= radius
    swap = valid & ~hit & (near & mask[:, None, :]).any(-1)
    return dict(
        eligible=int(mask.sum()),
        returned=int(valid.sum()),
        correct=int(hit.sum()),
        coverage=float(hit.sum() / mask.sum()),
        swap_rate=float(swap.sum() / valid.sum()) if valid.any() else None,
    )
