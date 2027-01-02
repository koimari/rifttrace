"""Score pre-aligned arrays. An absent prediction stays in the denominator."""

import numpy as np


def _mask(values):
    # Casting NaN or the string "False" to bool silently includes a sample.
    array = np.asarray(values)
    if array.dtype.kind == "b":
        return array
    if array.dtype.kind not in "iuf" or not ((array == 0) | (array == 1)).all():
        raise ValueError("A mask must contain booleans or numeric zeros and ones")
    return array.astype(bool)


def _distance(radius):
    distance = np.asarray(radius)
    if (
        distance.ndim
        or distance.dtype.kind not in "iuf"
        or not np.isfinite(distance)
        or distance < 0
    ):
        raise ValueError("The radius must be one finite nonnegative distance")
    return distance


def _teams(teams, champions):
    side = np.asarray(teams)
    if side.shape != (champions,) or not np.isin(side, ["blue", "red"]).all():
        raise ValueError('teams must contain one "blue" or "red" label per champion')
    return side


def _outcomes(predicted, reference, eligible, radius):
    radius = _distance(radius)
    xy, target = np.asarray(predicted, float), np.asarray(reference, float)
    mask = _mask(eligible)
    if xy.shape != target.shape or xy.shape != mask.shape + (2,) or mask.ndim != 2:
        raise ValueError("Check timestamp, champion and coordinate dimensions")
    if not np.isfinite(target[mask]).all():
        raise ValueError("Eligible reference positions must be finite")
    if not mask.any():
        raise ValueError("No eligible samples")
    valid = mask & np.isfinite(xy).all(-1)
    hit = valid & (np.linalg.norm(xy - target, axis=-1) <= radius)
    return xy, target, mask, valid, hit


def _nearby_errors(near, swap, hit):
    """Partition the numerator of the swap proxy into player samples."""
    counts = near.sum(-1)
    unique = near & (swap & (counts == 1))[..., None]
    reciprocal = (unique & unique.swapaxes(1, 2)).any(-1)
    duplicate = (unique & hit[:, None, :]).any(-1)
    ambiguous = swap & (counts > 1)
    unresolved = swap & ~(reciprocal | duplicate | ambiguous)
    return dict(
        reciprocal=int(reciprocal.sum()),
        duplicate=int(duplicate.sum()),
        ambiguous=int(ambiguous.sum()),
        unresolved=int(unresolved.sum()),
    )


def score(predicted, reference, eligible, radius=450.0, *, alive=None, teams=None, by_match=False):
    """Score [time, champion, 2] positions using [time, champion] masks.

    Only eligible players enter the counts. By default they also form the
    comparison set for the swap proxy. When scoring a subset, pass a wider
    alive mask to include other living champions as possible matches.
    Optionally provide one "blue" or "red" label per champion to break
    down incorrect returned positions by nearby players' teams.
    With by_match=True, classify errors near another player by whether
    the two estimates crossed, coincided with the same reference, or
    lack a unique, confirmed counterpart. A reciprocal pair counts twice.
    """
    xy, target, mask, valid, hit = _outcomes(predicted, reference, eligible, radius)
    comparison = mask if alive is None else _mask(alive)
    if comparison.shape != mask.shape or (mask & ~comparison).any():
        raise ValueError("The alive mask must match the shape and include all eligible players")
    if not np.isfinite(target[comparison]).all():
        raise ValueError("Living champions require finite reference positions")
    near = np.linalg.norm(xy[:, :, None, :] - target[:, None, :, :], axis=-1) <= radius
    near &= comparison[:, None, :]
    wrong = valid & ~hit
    swap = wrong & near.any(-1)
    report = dict(
        eligible=int(mask.sum()),
        returned=int(valid.sum()),
        correct=int(hit.sum()),
        coverage=float(hit.sum() / mask.sum()),
        swap_rate=float(swap.sum() / valid.sum()) if valid.any() else None,
    )
    if by_match:
        report["nearby_errors"] = _nearby_errors(near, swap, hit)
    if teams is not None:
        side = _teams(teams, mask.shape[1])
        same = side[:, None] == side[None, :]
        # A wrong position is outside the radius of its own champion.
        ally = (near & same).any(-1)
        opponent = (near & ~same).any(-1)
        report["error_proximity"] = dict(
            teammate_only=int((wrong & ally & ~opponent).sum()),
            opponent_only=int((wrong & opponent & ~ally).sum()),
            both=int((wrong & ally & opponent).sum()),
            neither=int((wrong & ~ally & ~opponent).sum()),
        )
    return report


def radius_score(predicted, reference, eligible, radii, *, level=0.8):
    """Evaluate predicted error radii for aligned [time, champion, 2] positions.

    Supply a single radius or one per position, chosen before seeing the
    reference. Coverage counts missing positions as failures. Quantile loss
    and mean radius describe returned positions only, in map units.
    """
    q = np.asarray(level)
    if q.ndim or q.dtype.kind not in "iuf" or not 0 < q < 1:
        raise ValueError("Expected a probability strictly between zero and one")
    xy, target, mask, valid, hit = _outcomes(predicted, reference, eligible, 450.0)
    sizes = np.asarray(radii)
    if sizes.ndim == 0:
        sizes = np.broadcast_to(_distance(radii), mask.shape)
    if sizes.shape != mask.shape or sizes.dtype.kind not in "iuf":
        raise ValueError("Supply one numeric radius or an array matching the eligibility mask")
    selected = sizes[valid]
    if not np.isfinite(selected).all() or (selected < 0).any():
        raise ValueError("Every returned position needs a finite nonnegative radius")
    residual = np.linalg.norm(xy[valid] - target[valid], axis=-1) - selected
    loss = np.maximum(q * residual, (q - 1) * residual)
    total, returned = int(mask.sum()), int(valid.sum())
    covered, correct = int((residual <= 0).sum()), int(hit.sum())
    return dict(
        level=float(q),
        eligible=total,
        returned=returned,
        covered=covered,
        coverage=covered / total,
        returned_coverage=covered / returned if returned else None,
        mean_radius=float(selected.mean()) if returned else None,
        quantile_loss=float(loss.mean()) if returned else None,
        correct_at_450=correct,
        coverage_at_450=correct / total,
    )


def paired_score(baseline, candidate, reference, eligible, radius=450.0):
    """Compare two runs on the same aligned [time, champion, 2] reference.

    Rows of transitions describe the baseline, columns the candidate. Each
    eligible position counts once, even if neither run returned a position.
    Coverage change is a signed fraction of all eligible positions.
    """
    def outcomes(xy):
        _, _, mask, valid, hit = _outcomes(xy, reference, eligible, radius)
        return {"correct": hit, "misplaced": valid & ~hit, "missing": mask & ~valid}

    before = outcomes(baseline)
    after = outcomes(candidate)
    transitions = {
        old: {new: int((left & right).sum()) for new, right in after.items()}
        for old, left in before.items()
    }
    count = int(np.count_nonzero(eligible))
    gained = int((after["correct"] & ~before["correct"]).sum())
    lost = int((before["correct"] & ~after["correct"]).sum())
    return dict(
        eligible=count,
        baseline_correct=int(before["correct"].sum()),
        candidate_correct=int(after["correct"].sum()),
        gained=gained,
        lost=lost,
        coverage_change=(gained - lost) / count,
        transitions=transitions,
    )


def paired_interval(baseline, candidate, reference, eligible, blocks, radius=450.0, *, seed=71):
    """Estimate a 95% bootstrap interval for the change in position coverage.

    Supply an integer block ID per tick. Resample whole blocks with replacement
    so champions, adjacent ticks and the two predictions stay paired. Each draw
    uses total hits divided by total eligible positions across its sampled blocks.
    Draws without eligible positions have no defined coverage and are skipped.
    With fewer than two contributing blocks the interval is undefined.
    """
    _, _, mask, _, before = _outcomes(baseline, reference, eligible, radius)
    after = _outcomes(candidate, reference, eligible, radius)[-1]
    change = after.sum(axis=1) - before.sum(axis=1)
    return _block_interval(mask, change, blocks, seed, "coverage_change")


def paired_loss_interval(
    baseline, candidate, reference, eligible, blocks, baseline_confidence, candidate_confidence,
    *, seed=71,
):
    """Compare 450-unit hit log loss in nats on shared returns only.

    Inputs are aligned [time, champion, 2] positions, [time, champion]
    masks and probabilities, and one integer block ID per tick. Each run
    is scored against its own hit event. Negative change favors the
    candidate. Use paired_interval separately for coverage including misses.
    """
    _, _, _, first, before = _outcomes(baseline, reference, eligible, 450.0)
    _, _, _, second, after = _outcomes(candidate, reference, eligible, 450.0)
    shared = first & second

    def losses(confidence, hit):
        p = _probabilities(confidence, shared)
        return _log_losses(p, hit[shared])

    delta = np.zeros(shared.shape)
    delta[shared] = losses(candidate_confidence, after) - losses(baseline_confidence, before)
    stats = _block_interval(shared, delta.sum(axis=1), blocks, seed, "log_loss_change")
    return dict(shared=int(shared.sum()), **stats)


def _block_interval(mask, tick_change, blocks, seed, statistic):
    """Resample paired sums and counts together, preserving unequal block sizes."""
    ids = np.asarray(blocks)
    if ids.shape != (len(mask),) or ids.dtype.kind not in "iu":
        raise ValueError("Provide one integer block ID per tick")
    labels, index = np.unique(ids, return_inverse=True)
    count = len(labels)
    total = np.bincount(index, weights=mask.sum(axis=1))
    change = np.bincount(index, weights=tick_change)
    active = int(np.count_nonzero(total))
    result = dict(
        blocks=count,
        contributing_blocks=active,
        valid_draws=0,
        lower=None,
        upper=None,
    )
    result[statistic] = float(change.sum() / total.sum()) if active else None
    if active < 2:
        return result

    rng = np.random.default_rng(seed)
    # Bound temporary memory even when IDs span many games or short blocks.
    batch_size = max(1, 250_000 // count)
    draws = 5_000
    ratios = []
    for start in range(0, draws, batch_size):
        picks = rng.integers(count, size=(min(batch_size, draws - start), count))
        denominator = total[picks].sum(axis=1)
        numerator = change[picks].sum(axis=1)
        valid = denominator > 0
        ratios.append(numerator[valid] / denominator[valid])
    changes = np.concatenate(ratios)
    if changes.size:
        lower, upper = np.percentile(changes, [2.5, 97.5])
        result.update(valid_draws=len(changes), lower=float(lower), upper=float(upper))
    return result


def endpoint_score(
    predicted, reference, eligible, *, confidence=None, movement_probability=None,
    movement_fallback=None,
):
    """Score one fixed-horizon endpoint per champion and split by displacement.

    Predictions have shape [route, 2]. Reference paths have shape [route,
    step, 2] and include the start. Only the first and last labels matter.
    Each eligible route counts once, including missing predictions.
    A move has net displacement >= 450. A hit has endpoint error <= 450.
    Optional confidence is one probability of a hit per route.
    Supply movement_probability separately for net displacement >= 450.
    A probability >= 0.5 predicts a move. NaN means no movement forecast.
    Pass a fixed movement_fallback to score all eligible routes in nats.
    Missing calls use that probability only for loss and never earn hits.
    """
    xy = np.asarray(predicted, float)
    if xy.ndim != 2:
        raise ValueError("Supply one endpoint per route")
    p = None
    if confidence is not None:
        p = np.asarray(confidence)
        if p.shape != (len(xy),):
            raise ValueError("Supply one confidence per route")
        p = p[:, None]
    result = ranked_endpoint_score(
        xy[:, None], reference, eligible, confidence=p, movement_probability=movement_probability,
        movement_fallback=movement_fallback,
    )
    row = result["by_budget"][0]
    del row["options"]
    return row


def ranked_endpoint_score(
    predicted, reference, eligible, *, confidence=None, movement_probability=None,
    movement_fallback=None,
):
    """Score ordered endpoints shaped [route, option, 2] at each option count.

    Only the start and end of each reference path are required. Each route
    counts once per budget, even when several options hit within 450 units.
    Optional confidence[route, k-1] is the probability that at least one
    of the first k positions hits. It must be nondecreasing after the first
    return. Empty and duplicate options still consume a slot.
    Optional movement_probability is a single forecast per route, fixed
    across budgets. Both decisions must succeed on the same route for
    movement["both_coverage"]. Missing calls stay in the denominator.
    With movement_fallback, movement["log_loss"] fills missing calls with
    this same prior at every budget. baseline_log_loss uses it on every route.
    """
    paths = np.asarray(reference, float)
    xy = np.asarray(predicted, float)
    mask = _mask(eligible)
    if (
        paths.ndim != 3 or paths.shape[1] < 2 or paths.shape[2] != 2
        or xy.ndim != 3 or not xy.shape[1] or xy.shape[2] != 2
        or len(xy) != len(paths) or mask.shape != (len(paths),)
    ):
        raise ValueError("Supply ranked endpoints, one reference path and one flag per route")
    start, end = paths[:, 0], paths[:, -1]
    if not mask.any() or not np.isfinite(start[mask]).all() or not np.isfinite(end[mask]).all():
        raise ValueError("Select at least one route with finite start and end positions")
    moving = np.zeros_like(mask)
    moving[mask] = np.linalg.norm(end[mask] - start[mask], axis=-1) >= 450
    motion = None
    if movement_fallback is not None:
        if movement_probability is None:
            raise ValueError("Supply movement_probability when using movement_fallback")
        movement_fallback = _fallback_probability(movement_fallback)
    if movement_probability is not None:
        values = np.asarray(movement_probability)
        if values.shape != mask.shape or values.dtype.kind not in "iuf":
            raise ValueError("Supply one numeric movement probability per route")
        motion = values.astype(float)
        if ((motion[mask] < 0) | (motion[mask] > 1)).any():
            raise ValueError("Use movement probabilities in [0, 1] or NaN for a missing call")
    probs = None
    if confidence is not None:
        probs = np.asarray(confidence)
        if probs.shape != xy.shape[:2] or probs.dtype.kind not in "iuf":
            raise ValueError("Supply numeric confidence for each route and budget")
        probs = probs.astype(float)
    returned = np.zeros_like(mask)
    hit = np.zeros_like(mask)
    rows = []
    for index, option in enumerate(xy.swapaxes(0, 1)):
        valid = mask & np.isfinite(option).all(-1)
        hit[valid] |= np.linalg.norm(option[valid] - end[valid], axis=-1) <= 450
        p = None if probs is None else probs[:, index]
        if p is not None and index and (p[returned] < probs[returned, index - 1]).any():
            raise ValueError("Cumulative confidence cannot decrease as options are added")
        returned |= valid
        if p is not None and not ((p[returned] >= 0) & (p[returned] <= 1)).all():
            raise ValueError("Returned positions require finite confidence in [0, 1]")
        stats = _endpoint_report(mask, moving, returned, hit, p, motion, movement_fallback)
        rows.append(dict(options=index + 1, **stats))
    return dict(eligible=int(mask.sum()), by_budget=rows)


def _endpoint_report(mask, moving, returned, hit, p, motion, fallback):

    def report(selected):
        count = int(selected.sum())
        if not count:
            return None
        calls = selected & returned
        total = int(calls.sum())
        correct = int(hit[selected].sum())
        scored = p is not None and total > 0
        result = dict(
            eligible=count, returned=total, correct=correct, coverage=correct / count,
            returned_accuracy=correct / total if total else None,
            mean_confidence=float(p[calls].mean()) if scored else None,
            returned_log_loss=_binary_log_loss(p[calls], hit[calls]) if scored else None,
        )
        if motion is not None:
            issued = selected & np.isfinite(motion)
            right = issued & ((motion >= 0.5) == moving)
            accurate = int(right.sum())
            both = int((right & hit).sum())
            result["movement"] = dict(
                returned=int(issued.sum()), correct=accurate, accuracy=accurate / count,
                returned_log_loss=_binary_log_loss(motion[issued], moving[issued]),
                both_returned=int((issued & returned).sum()),
                both_correct=both, both_coverage=both / count,
            )
            if fallback is not None:
                target = moving[selected]
                baseline = np.broadcast_to(fallback, target.shape)
                filled = np.where(issued[selected], motion[selected], fallback)
                result["movement"].update(
                    fallback=fallback,
                    log_loss=_binary_log_loss(filled, target),
                    baseline_log_loss=_binary_log_loss(baseline, target),
                )
        return result

    return dict(**report(mask), moving=report(mask & moving), near_start=report(mask & ~moving))


def _route_confidence(confidence, shape):
    p = np.asarray(confidence)
    if p.shape != shape or p.dtype.kind not in "iuf":
        raise ValueError(f"Supply numeric route confidence with shape {shape}")
    return p.astype(float)


def _route_reliability(p, returned, hit):
    values = p[returned]
    if not ((values >= 0) & (values <= 1)).all():
        raise ValueError("Complete routes require finite confidence in [0, 1]")
    observed = hit[returned]
    return dict(
        returned_accuracy=float(observed.mean()) if values.size else None,
        mean_confidence=float(values.mean()) if values.size else None,
        returned_log_loss=_binary_log_loss(values, observed),
    )


def route_score(predicted, reference, eligible, radius=450.0, *, confidence=None):
    """Score aligned paths with shape [route, step, 2] and a [route] mask.

    One route represents one champion over a fixed time window. A route
    succeeds only if every step is returned within radius. The per-step
    counts distinguish a correct endpoint from an unbroken correct path.
    Optional confidence is one probability per route that every step hits.
    Only complete returned routes contribute to the confidence statistics.
    """
    xy = np.asarray(predicted)
    selected = _mask(eligible)
    if xy.ndim != 3 or not xy.shape[1] or selected.shape != (xy.shape[0],):
        raise ValueError("Expected nonempty paths and one eligibility flag per route")
    mask = np.broadcast_to(selected[:, None], xy.shape[:2])
    _, _, _, valid, hit = _outcomes(xy, reference, mask, radius)
    through = np.logical_and.accumulate(hit, axis=1).sum(axis=0)
    count = int(selected.sum())
    complete = int(through[-1])
    result = dict(
        eligible=count,
        all_returned=int(valid.all(axis=1).sum()),
        all_correct=complete,
        coverage=complete / count,
        by_step=[
            dict(returned=int(n), correct=int(h), correct_through=int(c))
            for n, h, c in zip(valid.sum(axis=0), hit.sum(axis=0), through)
        ],
    )
    if confidence is not None:
        p = _route_confidence(confidence, selected.shape)
        result.update(_route_reliability(p, valid.all(axis=1), hit.all(axis=1)))
    return result


def ranked_route_score(predicted, reference, eligible, radius=450.0, *, confidence=None):
    """Score ordered alternatives shaped [route, option, step, 2].

    At each budget k, a route succeeds if one of its first k options
    matches the reference at every step. A partial option uses a slot.
    The reference has shape [route, step, 2], with one flag per route.
    Optional confidence[route, k-1] is the probability of at least one
    complete success among the first k options. It must be nondecreasing
    from the first complete return onward.
    """
    paths = np.asarray(predicted)
    selected = _mask(eligible)
    if (
        paths.ndim != 4
        or not paths.shape[1]
        or not paths.shape[2]
        or selected.shape != (paths.shape[0],)
    ):
        raise ValueError("Expected ranked paths with steps and one eligibility flag per route")
    mask = np.broadcast_to(selected[:, None], (len(paths), paths.shape[2]))
    p = None if confidence is None else _route_confidence(confidence, paths.shape[:2])
    count = int(selected.sum())
    returned = np.zeros(len(paths), bool)
    correct = np.zeros(len(paths), bool)
    rows = []
    for rank, option in enumerate(paths.swapaxes(0, 1), start=1):
        _, _, _, valid, hit = _outcomes(option, reference, mask, radius)
        if p is not None and rank > 1 and (p[returned, rank - 1] < p[returned, rank - 2]).any():
            raise ValueError("Cumulative confidence cannot decrease as options are added")
        # Require a complete match before accumulating across alternatives.
        returned |= valid.all(axis=1)
        correct |= hit.all(axis=1)
        hits = int(correct.sum())
        row = dict(
            options=rank, returned=int(returned.sum()), correct=hits, coverage=hits / count
        )
        if p is not None:
            row.update(_route_reliability(p[:, rank - 1], returned, correct))
        rows.append(row)
    return dict(eligible=count, by_budget=rows)


def _departure_steps(paths):
    """Return the first step outside the starting radius, or zero for a stay."""
    distance = np.linalg.norm(paths[:, 1:] - paths[:, :1], axis=-1)
    away = distance >= 450
    return np.where(away.any(1), away.argmax(1) + 1, 0)


def _log_losses(p, observed):
    likelihood = np.where(observed, p, 1 - p)
    return -np.log(np.maximum(likelihood, 1e-12))


def _binary_log_loss(p, observed):
    return float(_log_losses(p, observed).mean()) if len(p) else None


def _departure_ranking(p, event):
    """Rank returned calls by decreasing probability, processing ties together."""
    moves = int(event.sum())
    stays = len(event) - moves
    result = dict(
        departures=moves, stays=stays, prevalence=moves / len(event) if len(event) else None,
        average_precision=None, roc_auc=None,
    )
    if not moves or not stays:
        return result

    order = np.argsort(-p)
    scores = p[order]
    # Evaluate precision only after including every call with the same score.
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    positives = np.cumsum(event[order])[ends]
    negatives = ends + 1 - positives
    group_moves = np.diff(positives, prepend=0)
    precision = positives / (ends + 1)
    result["average_precision"] = float(np.sum(group_moves * precision) / moves)

    # For each departure, count stays ranked below it plus half of those tied.
    group_stays = np.diff(negatives, prepend=0)
    credit = stays - negatives + 0.5 * group_stays
    result["roc_auc"] = float(np.sum(group_moves * credit) / (moves * stays))
    return result


def _fallback_probability(fallback):
    prior = np.asarray(fallback)
    if prior.ndim or prior.dtype.kind not in "iuf" or not 0 <= prior <= 1:
        raise ValueError("Use one fallback probability in [0, 1]")
    return float(prior)


def _departure_targets(reference, eligible, fallback):
    target = np.asarray(reference, float)
    mask = _mask(eligible)
    if (
        target.ndim != 3 or target.shape[1] < 2 or target.shape[2] != 2
        or mask.shape != (len(target),)
    ):
        raise ValueError("Supply a start and later samples and one flag per route")
    target = target[mask]
    if not len(target) or not ((target >= 0) & (target <= 14870)).all():
        raise ValueError("Select complete reference paths in the range 0 through 14870")
    return mask, _departure_steps(target) > 0, _fallback_probability(fallback)


def _departure_calls(probability, mask):
    values = np.asarray(probability)
    if values.shape != mask.shape or values.dtype.kind not in "iuf":
        raise ValueError("Use one numeric departure probability per route")
    p = values[mask].astype(float)
    if ((p < 0) | (p > 1)).any():
        raise ValueError("Use probabilities in [0, 1] or NaN for a missing forecast")
    return p, ~np.isnan(p), values.dtype


def paired_departure_interval(
    baseline, candidate, reference, eligible, blocks, *, fallback=0.5, seed=71,
):
    """Compare two departure forecasts on the same routes with 95% block intervals.

    Supply one integer block ID per route. Give dependent routes the same
    ID so they are resampled together. Each change is candidate minus baseline.
    Missing calls fail accuracy and use the same fallback for full log loss.
    Shared log loss includes only routes with both forecasts. A statistic
    needs two contributing blocks for an interval and one for a point estimate.
    """
    mask, event, prior = _departure_targets(reference, eligible, fallback)
    ids = np.asarray(blocks)
    if ids.shape != mask.shape or ids.dtype.kind not in "iu":
        raise ValueError("Provide one integer block ID per route")

    def outcomes(values):
        p, returned, _ = _departure_calls(values, mask)
        correct = returned & ((p >= 0.5) == event)
        loss = _log_losses(np.where(returned, p, prior), event)
        return returned, correct.astype(int), loss

    old, before, first = outcomes(baseline)
    new, after, second = outcomes(candidate)
    shared = old & new

    def interval(delta, include):
        selected = np.zeros_like(mask)
        selected[mask] = include
        change = np.zeros(len(mask))
        change[selected] = delta[include]
        return _block_interval(selected[:, None], change, ids, seed, "change")

    all_routes = np.ones(len(event), dtype=bool)
    return dict(
        eligible=len(event), baseline_returned=int(old.sum()), candidate_returned=int(new.sum()),
        shared=int(shared.sum()), fallback=prior,
        accuracy=interval(after - before, all_routes),
        log_loss=interval(second - first, all_routes),
        shared_log_loss=interval(second - first, shared),
    )


def departure_score(
    probability, reference, eligible, *, fallback=0.5, by_class=False, ranking=False,
    reliability=False,
):
    """Score one departure probability per route over the supplied horizon.

    Reference paths have shape [route, step, 2] and include the start.
    Any later sample at least 450 units from that start counts as a departure.
    Probabilities of 0.5 or higher call a departure. A NaN is a missing call
    and never earns a correct decision. Only the full log loss substitutes
    the fixed fallback probability. Both losses use natural logs.

    Set by_class=True for counts, recall and losses on actual departures
    and stays separately. Balanced accuracy averages their recalls and
    is undefined (None) when either reference class is absent.

    Set ranking=True to measure how well returned probabilities separate
    departures from stays across thresholds. Average precision and ROC AUC
    require both classes among returned calls. Missing calls never enter
    the ranking, even when a fallback is supplied for log loss.

    Set reliability=True to compare returned departure probabilities with
    observed event rates in ten equal-width bins. Brier score and expected
    calibration error (ECE) also exclude missing calls.
    """
    mask, event, prior = _departure_targets(reference, eligible, fallback)
    p, returned, dtype = _departure_calls(probability, mask)
    called = returned & (p >= 0.5)
    hits = int((called & event).sum())
    stays = int((returned & ~called & ~event).sum())
    events = int(event.sum())
    filled = np.where(returned, p, prior)
    report = dict(
        eligible=len(p), returned=int(returned.sum()), events=events,
        correct=hits + stays, accuracy=(hits + stays) / len(p),
        correct_departures=hits, correct_stays=stays,
        false_departures=int((called & ~event).sum()),
        recall=hits / events if events else None,
        fallback=float(prior),
        log_loss=_binary_log_loss(filled, event),
        returned_log_loss=_binary_log_loss(p[returned], event[returned]),
    )
    if by_class:
        groups = {}
        for name, subset, correct in (("departure", event, hits), ("stay", ~event, stays)):
            count = int(subset.sum())
            calls = subset & returned
            groups[name] = dict(
                eligible=count, returned=int(calls.sum()), correct=correct,
                recall=correct / count if count else None,
                log_loss=_binary_log_loss(filled[subset], event[subset]),
                returned_log_loss=_binary_log_loss(p[calls], event[calls]),
            )
        report["by_class"] = groups
        report["balanced_accuracy"] = (
            (groups["departure"]["recall"] + groups["stay"]["recall"]) / 2
            if 0 < events < len(p) else None
        )
    if ranking:
        report["ranking"] = _departure_ranking(p[returned], event[returned])
    if reliability:
        report["reliability"] = _reliability(
            p[returned], event[returned], dtype, mean_key="mean_probability", rate_key="event_rate"
        )
    return report


def _movement_events(paths):
    """Return first step numbers, with zero reserved for no event."""
    departure = _departure_steps(paths)

    # The map's upper endpoints belong to the last row and column.
    cells = np.minimum((paths // 1487).astype(int), 9)
    cell = cells[..., 0] + 10 * cells[..., 1]
    entered = (cell[:, 1:-1] != cell[:, :1]) & (cell[:, 1:-1] == cell[:, 2:])
    arrival = np.where(entered.any(1), entered.argmax(1) + 1, 0)
    destination = cell[np.arange(len(cell)), arrival]
    return departure, arrival, destination


def departure_time_score(probability, reference, eligible, *, fallback=None):
    """Score the exact first departure step, including a possible return.

    Supply one probability per reference sample, including the start.
    Column zero means the player stayed less than 450 units away throughout.
    Column s > 0 means step s was the first at least 450 units away.
    The largest probability wins, with ties going to the lowest column.

    All-NaN rows miss the hard decision. Only full natural-log loss uses
    the fixed fallback distribution (uniform over columns by default).
    """
    target = np.asarray(reference, float)
    mask = _mask(eligible)
    if (
        target.ndim != 3 or target.shape[1] < 2 or target.shape[2] != 2
        or mask.shape != (len(target),)
    ):
        raise ValueError("Supply a start and later samples and one flag per route")
    observed = _departure_steps(_complete_paths(target, mask))
    return _event_score(probability, mask, target.shape[1], fallback, observed, "correct_departures")


def arrival_score(probability, reference, eligible, *, fallback=None):
    """Score the joint distribution of first arrival step and destination.

    For T samples including the start, use 1 + 100 * (T - 2) columns.
    Column zero means no new cell occupied for two consecutive samples.
    For entry at step s, use 1 + 100 * (s - 1) + cell, with x varying
    fastest. The highest probability wins, ties favor the first column.

    All-NaN rows miss the hard decision. Only full natural-log loss uses
    the fixed fallback distribution (uniform over columns by default).
    """
    target = np.asarray(reference, float)
    mask = _mask(eligible)
    if (
        target.ndim != 3 or target.shape[1] < 3 or target.shape[2] != 2
        or mask.shape != (len(target),)
    ):
        raise ValueError("Supply at least three samples and one flag per route")
    width = 1 + 100 * (target.shape[1] - 2)
    _, arrival, cell = _movement_events(_complete_paths(target, mask))
    observed = np.where(arrival > 0, 1 + 100 * (arrival - 1) + cell, 0)
    return _event_score(probability, mask, width, fallback, observed, "correct_arrivals")


def _complete_paths(target, mask):
    target = target[mask]
    if not len(target) or not ((target >= 0) & (target <= 14870)).all():
        raise ValueError("Select complete reference paths in the range 0 through 14870")
    return target


def _event_score(probability, mask, width, fallback, observed, hit_key):
    """Score a categorical forecast with column zero reserved for absence."""
    p = np.asarray(probability)
    if p.shape != (len(mask), width) or p.dtype.kind not in "iuf":
        raise ValueError(f"Supply {width} numeric probabilities per route")

    def validate(rows, required=True):
        normalized = np.isclose(rows.sum(axis=-1, dtype=float), 1, rtol=0, atol=1e-6)
        if (
            ((rows < 0) | (rows > 1)).any()
            or (required & ~normalized).any()
        ):
            raise ValueError("Use probabilities in [0, 1] summing to one")

    prior = np.full(width, 1 / width) if fallback is None else np.asarray(fallback)
    if prior.shape != (width,) or prior.dtype.kind not in "iuf":
        raise ValueError(f"Supply one fallback distribution with {width} columns")
    validate(prior)
    p = p[mask]
    returned = ~np.isnan(p).all(axis=1)
    validate(p, returned)

    event = observed > 0
    hit = returned & (p.argmax(axis=1) == observed)
    likelihood = p[np.arange(len(p)), observed].astype(float)
    likelihood[~returned] = prior[observed[~returned]]
    loss = -np.log(np.maximum(likelihood, 1e-12))
    return dict(
        eligible=len(p), returned=int(returned.sum()), events=int(event.sum()),
        correct=int(hit.sum()), accuracy=float(hit.mean()),
        **{hit_key: int((hit & event).sum())},
        correct_absences=int((hit & ~event).sum()),
        log_loss=float(loss.mean()),
        returned_log_loss=float(loss[returned].mean()) if returned.any() else None,
    )


def _movement_paths(predicted, reference, eligible):
    xy = np.asarray(predicted, float)
    target = np.asarray(reference, float)
    mask = _mask(eligible)
    if (
        xy.ndim != 3 or xy.shape[1] < 3 or xy.shape[2] != 2
        or target.shape != xy.shape or mask.shape != (len(xy),)
    ):
        raise ValueError("Expected aligned paths with at least three steps and one flag per route")
    xy, target = xy[mask], target[mask]
    if not len(target) or not np.isfinite(target).all():
        raise ValueError("Select at least one route with complete reference coordinates")
    returned = np.isfinite(xy).all(axis=(1, 2))
    xy[~returned] = 0
    for paths in (xy, target):
        if ((paths < 0) | (paths > 14870)).any():
            raise ValueError("Use map coordinates from 0 through 14870")
    return xy, target, mask, returned


def trace_score(predicted, reference, eligible, *, confidence=None):
    """Score one complete path and its exact movement events together.

    Use aligned [route, step, 2] paths with the start and at least two
    subsequent samples. Every location must be within 450 units. Departure
    and arrival must match exactly as in movement_score with tolerance=0,
    including the arrival cell when present. Correct absences count.
    Confidence is the probability of passing all checks on the same route.
    """
    xy, target, mask, returned = _movement_paths(predicted, reference, eligible)
    route = returned & (np.linalg.norm(xy - target, axis=-1) <= 450).all(axis=1)
    dep, arr, cell = _movement_events(xy)
    ref_dep, ref_arr, ref_cell = _movement_events(target)
    timing = returned & (dep == ref_dep) & (arr == ref_arr) & ((arr == 0) | (cell == ref_cell))
    hit = route & timing
    total = int(returned.sum())
    correct = int(hit.sum())
    mean = loss = None
    if confidence is not None:
        values = np.asarray(confidence)
        if values.shape != mask.shape or values.dtype.kind not in "iuf":
            raise ValueError("Supply one numeric confidence per trace")
        p = _probabilities(values[mask], returned)
        if total:
            mean = float(p.mean())
            loss = _binary_log_loss(p, hit[returned])
    return dict(
        eligible=len(target), returned=total, route_correct=int(route.sum()),
        timing_correct=int(timing.sum()), correct=correct, coverage=correct / len(target),
        returned_accuracy=correct / total if total else None,
        mean_confidence=mean, returned_log_loss=loss,
    )


def movement_score(predicted, reference, eligible, *, tolerance=1):
    """Compare departure and arrival on aligned [route, step, 2] paths.

    Include the start at step zero. Departure is the first sample at least
    450 units from that path's start. Arrival is the first sample in a new
    10-by-10 map cell occupied for two consecutive samples. An arrival hit
    requires the correct cell. Both times allow an error of tolerance steps.
    An incomplete prediction misses all reference events on its route.
    """
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, np.integer)) or tolerance < 0:
        raise ValueError("Use a nonnegative integer tolerance in steps")
    xy, target, _, returned = _movement_paths(predicted, reference, eligible)

    dep, arr, cell = _movement_events(xy)
    ref_dep, ref_arr, ref_cell = _movement_events(target)

    def compare(step, truth, same_place=True):
        event = truth > 0
        called = returned & (step > 0)
        hit = called & event & same_place & (np.abs(step - truth) <= tolerance)
        events, calls, correct = int(event.sum()), int(called.sum()), int(hit.sum())
        return dict(
            events=events, calls=calls, correct=correct,
            false_events=int((called & ~event).sum()),
            correct_absences=int((returned & ~called & ~event).sum()),
            precision=correct / calls if calls else None,
            recall=correct / events if events else None,
        )

    return dict(
        eligible=len(target),
        all_returned=int(returned.sum()),
        departure=compare(dep, ref_dep),
        arrival=compare(arr, ref_arr, cell == ref_cell),
    )


def cluster_mask(reference, alive, teams, *, min_per_team=3, max_distance=2000.0):
    """Select living champions in connected groups using only reference data.

    At each tick, link living players at most max_distance units apart.
    Select every member of each component with at least min_per_team on
    both sides. Proximity alone cannot establish participation in combat.
    The result is a [time, champion] mask, possibly all False.
    """
    xy = np.asarray(reference, float)
    living = _mask(alive)
    if living.ndim != 2 or xy.shape != living.shape + (2,):
        raise ValueError("Check timestamp, champion and coordinate dimensions")
    if not np.isfinite(xy[living]).all():
        raise ValueError("Living champions require finite reference positions")
    side = _teams(teams, living.shape[1])
    minimum = np.asarray(min_per_team)
    if minimum.ndim or minimum.dtype.kind not in "iu" or minimum < 1:
        raise ValueError("min_per_team must be a positive integer")
    distance = _distance(max_distance)

    # A dead player may have no coordinates and cannot bridge two groups.
    points = np.where(living[..., None], xy, 0.0)
    links = np.linalg.norm(points[:, :, None] - points[:, None, :], axis=-1) <= distance
    links &= living[:, :, None] & living[:, None, :]
    # Transitive closure over the small roster, vectorized over time.
    for i in range(living.shape[1]):
        links |= links[:, :, i, None] & links[:, None, i, :]
    blue = links[:, :, side == "blue"].sum(axis=-1)
    red = links[:, :, side == "red"].sum(axis=-1)
    return (blue >= minimum) & (red >= minimum)


def group_score(predicted, reference, eligible, radius=450.0):
    """Count ticks where every eligible champion is within radius of its own reference.

    Each tick with at least one eligible champion has equal weight. A missing
    position fails the whole tick. The caller supplies group membership via
    the [time, champion] mask, independently of the predictions.
    """
    _, _, mask, valid, hit = _outcomes(predicted, reference, eligible, radius)
    size = mask.sum(axis=1)
    returned = valid.sum(axis=1) == size
    correct = hit.sum(axis=1) == size

    def summarize(selected):
        ticks = int(selected.sum())
        hits = int(correct[selected].sum())
        return dict(
            ticks=ticks,
            all_returned=int(returned[selected].sum()),
            all_correct=hits,
            coverage=hits / ticks,
        )

    active = size > 0
    return dict(
        **summarize(active),
        by_size=[
            dict(size=int(n), **summarize(size == n))
            for n in np.unique(size[active])
        ],
    )


def _probabilities(confidence, valid):
    values = np.asarray(confidence)
    if values.shape != valid.shape:
        raise ValueError("Confidence must match the eligibility mask")
    p = values[valid].astype(float)
    if not (np.isfinite(p) & (p >= 0) & (p <= 1)).all():
        raise ValueError("Returned positions require finite confidence in [0, 1]")
    return p


def calibration(predicted, reference, eligible, confidence):
    """Compare confidence with correctness within 450 units on pre-aligned positions.

    Confidence has the same [time, champion] shape as the eligibility mask.
    Missing positions count against coverage. Only returned positions enter
    the probability scores. Log loss uses natural logarithms with a floor
    of 1e-12 on the probability assigned to the observed outcome.
    Empty groups have undefined rates (None).
    """
    _, _, mask, valid, hit = _outcomes(predicted, reference, eligible, 450.0)
    values = np.asarray(confidence)
    p = _probabilities(values, valid)
    y = hit[valid]

    stats = _reliability(p, y, values.dtype, mean_key="mean_confidence", rate_key="accuracy")
    return dict(
        eligible=int(mask.sum()),
        returned=len(p),
        correct=int(y.sum()),
        coverage=float(y.sum() / mask.sum()),
        returned_accuracy=stats["accuracy"],
        mean_confidence=stats["mean_confidence"],
        brier=stats["brier"],
        log_loss=_binary_log_loss(p, y),
        ece=stats["ece"],
        bins=stats["bins"],
    )


def _reliability(p, y, dtype, *, mean_key, rate_key):
    """Compare returned probabilities with binary event frequencies."""
    # Match the export precision so a float32 score of 0.90 enters the top bin.
    edges = np.arange(1, 10) / 10
    if np.issubdtype(dtype, np.floating):
        edges = edges.astype(dtype)
    index = np.searchsorted(edges, p, side="right")
    counts = np.bincount(index, minlength=10)
    totals = np.bincount(index, weights=p, minlength=10)
    hits = np.bincount(index, weights=y, minlength=10)
    bins = [
        {
            "lower": i / 10,
            "upper": (i + 1) / 10,
            "count": int(n),
            mean_key: float(totals[i] / n) if n else None,
            rate_key: float(hits[i] / n) if n else None,
        }
        for i, n in enumerate(counts)
    ]
    return {
        mean_key: float(p.mean()) if len(p) else None,
        rate_key: float(y.mean()) if len(p) else None,
        "brier": float(np.mean((p - y) ** 2)) if len(p) else None,
        "ece": float(np.abs(totals - hits).sum() / len(p)) if len(p) else None,
        "bins": bins,
    }
