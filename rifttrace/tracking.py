import math
from dataclasses import dataclass

import numpy as np

BLUE_INDICES = tuple(range(5))
RED_INDICES = tuple(range(5, 10))
BLUE_FOUNTAIN, RED_FOUNTAIN = (6.0, 6.0), (94.0, 94.0)


def _finite_peaks(peaks):
    """Remove a malformed proposal from all channels without changing the input."""
    valid = np.isfinite(peaks).all(axis=0)
    if valid.all():
        return peaks
    # A zero detection score excludes the proposal from tracking and refinement.
    return np.where(valid[None], peaks, 0)


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _own_fountain(champ_idx: int) -> tuple[float, float]:
    return BLUE_FOUNTAIN if champ_idx < 5 else RED_FOUNTAIN


def _logit(conf: float) -> float:
    c = max(0.0, min(1.0, float(conf)))
    return math.log((c + 1e-4) / (1.0 - c + 1e-4))


@dataclass
class Cand:
    x: float
    y: float
    cx_px: float
    cy_px: float
    conf: float
    reid_idx: int = -1
    reid_sim: float = 0.0
    reid_margin: float = 0.0
    fused_logit: float = 0.0
    peak_index: int = -1


def viterbi_track_scaled(
    champ_idx: int,
    live_fis: list[int],
    cands_per_live: list[list[Cand]],
    *,
    fps: float,
    min_cand_conf: float = 0.08,
    miss_emission: float = -1.15,
    walk_quad_coef: float = 0.07,
    fountain_radius: float = 12.0,
    fountain_jump_cost: float = -2.2,
    non_fountain_jump_dist: float = 8.0,
    tp_conf_thresh: float = 0.65,
    tp_reid_margin_thresh: float = 0.08,
    tp_jump_cost: float = -9.5,
    forbidden_jump_cost: float = -30.0,
    motion_retain_conf: float = 0.10,
    motion_retain_bonus: float = 0.75,
    miss_to_cand_cost: float = -0.35,
    replay_jump_cost: float = -1.8,
) -> list[int]:
    """Global Viterbi DP scaled exactly to frame rate (`fps`).

    At 2 fps:  max_walk_per_tick = 5.5u
    At 10 fps: max_walk_per_tick = 1.1u
    At 30 fps: max_walk_per_tick = 0.367u (razor-tight frame-by-frame physics!)
    """
    n_live = len(live_fis)
    if n_live == 0:
        return []

    max_walk_per_tick = 11.0 / fps
    motion_retain_dist = max(0.8, 9.0 / fps)
    replay_gap_ticks = max(6, int(round(6.0 * fps)))
    fountain_min_dt_ticks = max(3, int(round(3.0 * fps)))
    short_dt_retain_ticks = max(2, int(round(1.0 * fps)))
    # Normalize velocity penalty back to per-second scale so physics weight is fps-invariant
    vel_scale = fps / 2.0

    fountain = _own_fountain(champ_idx)
    filtered: list[list[Cand]] = [
        [c for c in cands if c.conf >= min_cand_conf] for cands in cands_per_live
    ]

    c0 = filtered[0]
    dp_prev = [miss_emission] + [c.fused_logit for c in c0]
    miss_last: tuple[float, float, int] | None = None
    backptrs: list[list[int]] = []

    for i in range(1, n_live):
        dt = max(1, live_fis[i] - live_fis[i - 1])
        prev_cands = filtered[i - 1]
        curr_cands = filtered[i]
        n_prev = len(prev_cands) + 1
        n_curr = len(curr_cands) + 1

        dp_curr = [-1e18] * n_curr
        bp_curr = [0] * n_curr

        best_miss_sc = -1e18
        best_miss_s = 0
        for s_prev in range(n_prev):
            sc = dp_prev[s_prev]
            if sc > best_miss_sc:
                best_miss_sc = sc
                best_miss_s = s_prev
        dp_curr[0] = best_miss_sc + miss_emission
        bp_curr[0] = best_miss_s
        if best_miss_s > 0:
            pc_m = prev_cands[best_miss_s - 1]
            new_miss_last: tuple[float, float, int] | None = (pc_m.x, pc_m.y, i - 1)
        else:
            new_miss_last = miss_last

        max_walk_dist = max_walk_per_tick * dt
        is_replay_gap = dt > replay_gap_ticks

        for j, cand in enumerate(curr_cands, start=1):
            emit = cand.fused_logit
            d_fnt = _dist((cand.x, cand.y), fountain)
            tp_allowed = (cand.conf >= tp_conf_thresh) and (
                cand.reid_margin >= tp_reid_margin_thresh
            )

            # Option 0: MISSING -> candidate (enforce miss_last anti-teleport)
            if miss_last is None:
                m_trans = miss_to_cand_cost
            else:
                mx, my, m_li = miss_last
                dt_m = max(1, live_fis[i] - live_fis[m_li])
                d_m = _dist((mx, my), (cand.x, cand.y))
                if d_m <= max_walk_per_tick * dt_m:
                    v_norm = (d_m / dt_m) * vel_scale
                    m_trans = miss_to_cand_cost - walk_quad_coef * (v_norm * v_norm)
                elif dt_m > replay_gap_ticks:
                    m_trans = replay_jump_cost
                elif d_fnt < fountain_radius and dt_m >= fountain_min_dt_ticks:
                    m_trans = fountain_jump_cost
                elif d_m > non_fountain_jump_dist:
                    m_trans = tp_jump_cost if tp_allowed else forbidden_jump_cost
                else:
                    m_trans = miss_to_cand_cost - 1.2

            best_sc = dp_prev[0] + m_trans
            best_s = 0

            # Option 1..n_prev-1: prev_cand -> curr_cand
            for s_prev, pc in enumerate(prev_cands, start=1):
                d = _dist((pc.x, pc.y), (cand.x, cand.y))
                if d <= max_walk_dist:
                    v_norm = (d / dt) * vel_scale
                    trans = -walk_quad_coef * (v_norm * v_norm)
                    if (
                        dt <= short_dt_retain_ticks
                        and d <= motion_retain_dist
                        and cand.conf >= motion_retain_conf
                        and cand.reid_margin > -0.15
                    ):
                        trans += motion_retain_bonus
                elif is_replay_gap:
                    trans = replay_jump_cost
                elif d_fnt < fountain_radius and dt >= fountain_min_dt_ticks:
                    trans = fountain_jump_cost
                elif d > non_fountain_jump_dist:
                    trans = tp_jump_cost if tp_allowed else forbidden_jump_cost
                else:
                    v_norm = (d / dt) * vel_scale
                    trans = -walk_quad_coef * (v_norm * v_norm) - 0.8

                sc = dp_prev[s_prev] + trans
                if sc > best_sc:
                    best_sc = sc
                    best_s = s_prev

            dp_curr[j] = best_sc + emit
            bp_curr[j] = best_s

        backptrs.append(bp_curr)
        dp_prev = dp_curr
        miss_last = new_miss_last

    best_last = int(np.argmax(dp_prev))
    states = [0] * n_live
    states[-1] = best_last
    for i in range(n_live - 2, -1, -1):
        states[i] = backptrs[i][states[i + 1]]

    return [s - 1 for s in states]


def resolve_exclusive_ownership(
    live_fis: list[int],
    filtered_cands: list[list[list[Cand]]],
    chosen: list[list[int]],
    *,
    fps: float,
    collide_dist: float = 2.2,
    cluster_radius: float = 5.0,
    miss_emission: float = -1.15,
    tie_margin: float = 0.15,
    cont_bonus: float = 1.25,
) -> tuple[list[list[int]], int]:
    """Per-frame max-conf exclusive ownership with Re-ID tie-breaker on <0.15 margin."""
    n_live = len(live_fis)
    reassigned = 0
    cont_dist_per_tick = 11.0 / fps

    for i in range(n_live):
        dt_prev = max(1, live_fis[i] - live_fis[i - 1]) if i > 0 else 1
        max_cont = cont_dist_per_tick * dt_prev

        for team_idxs in (BLUE_INDICES, RED_INDICES):
            distinct_peaks: list[tuple[float, float]] = []
            for ck in team_idxs:
                for cand in filtered_cands[ck][i]:
                    if not any(_dist((cand.x, cand.y), dp) < collide_dist for dp in distinct_peaks):
                        distinct_peaks.append((cand.x, cand.y))

            for _ in range(len(team_idxs)):
                resolved_any = False
                for pa_i in range(len(team_idxs)):
                    ca = team_idxs[pa_i]
                    sa = chosen[ca][i]
                    if sa < 0:
                        continue
                    pa = filtered_cands[ca][i][sa]

                    for pb_i in range(pa_i + 1, len(team_idxs)):
                        cb = team_idxs[pb_i]
                        sb = chosen[cb][i]
                        if sb < 0:
                            continue
                        pb = filtered_cands[cb][i][sb]

                        if _dist((pa.x, pa.y), (pb.x, pb.y)) >= collide_dist:
                            continue

                        n_nearby = sum(
                            1 for dp in distinct_peaks if _dist(dp, (pa.x, pa.y)) <= cluster_radius
                        )
                        if n_nearby > 1:
                            continue

                        def _cont(ck: int, cand: Cand) -> float:
                            if i > 0 and chosen[ck][i - 1] >= 0:
                                prev_c = filtered_cands[ck][i - 1][chosen[ck][i - 1]]
                                if _dist((prev_c.x, prev_c.y), (cand.x, cand.y)) <= max_cont:
                                    return cont_bonus
                            return 0.0

                        # Primary: confidence (+ Re-ID margin tie-breaker when conf margin < 0.15)
                        if abs(pa.conf - pb.conf) < tie_margin:
                            sc_a = pa.fused_logit + _cont(ca, pa)
                            sc_b = pb.fused_logit + _cont(cb, pb)
                        else:
                            sc_a = pa.conf + 0.15 * _cont(ca, pa)
                            sc_b = pb.conf + 0.15 * _cont(cb, pb)

                        if sc_a >= sc_b:
                            loser, winner_pos = cb, (pa.x, pa.y)
                        else:
                            loser, winner_pos = ca, (pb.x, pb.y)

                        claimed = [
                            (
                                filtered_cands[ck][i][chosen[ck][i]].x,
                                filtered_cands[ck][i][chosen[ck][i]].y,
                            )
                            for ck in team_idxs
                            if ck != loser and chosen[ck][i] >= 0
                        ]
                        best_alt = -1
                        best_alt_sc = miss_emission
                        for alt_idx, alt_c in enumerate(filtered_cands[loser][i]):
                            if _dist((alt_c.x, alt_c.y), winner_pos) < collide_dist:
                                continue
                            if any(_dist((alt_c.x, alt_c.y), cp) < collide_dist for cp in claimed):
                                continue
                            if alt_c.fused_logit > best_alt_sc:
                                best_alt_sc = alt_c.fused_logit
                                best_alt = alt_idx

                        chosen[loser][i] = best_alt
                        reassigned += 1
                        resolved_any = True
                        break
                    if resolved_any:
                        break
                if not resolved_any:
                    break

    return chosen, reassigned
