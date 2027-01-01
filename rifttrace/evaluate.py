"""Score an export against independently annotated video timestamps."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .metrics import (
    calibration,
    cluster_mask,
    group_score,
    paired_interval,
    paired_loss_interval,
    paired_score,
    score,
)
from .summary import summarize


def _references(path, roster):
    """Read one complete roster for each annotated time, in any row order."""
    required = {"video_ms", "team", "champion", "alive", "x", "z"}
    samples = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if len(header) != len(set(header)) or set(header) - {"in_fight"} != required:
            raise ValueError("Expected video_ms,team,champion,alive,x,z and optional in_fight")

        for row in reader:
            try:
                if len(row) != len(header):
                    raise ValueError("Wrong number of columns")
                values = dict(zip(header, row))
                stamp = int(values["video_ms"])
                if not 0 <= stamp <= np.iinfo(np.int64).max:
                    raise ValueError("Expected nonnegative video milliseconds")
                key = (values["team"], values["champion"])
                if key not in roster:
                    raise ValueError("Team and champion must match the export")
                players = samples.setdefault(stamp, {})
                if key in players:
                    raise ValueError("Duplicate champion at the same time")
                alive, fight = values["alive"], values.get("in_fight", "0")
                if alive not in ("0", "1") or fight not in ("0", "1"):
                    raise ValueError("Use 0 or 1 for alive and in_fight")
                if alive == "0" and fight == "1":
                    raise ValueError("Only living champions can be marked in_fight")
                x, z = values["x"], values["z"]
                if alive == "0" and x == z == "":
                    point = (np.nan, np.nan)
                else:
                    point = (float(x), float(z))
                    if not np.isfinite(point).all():
                        raise ValueError("Expected finite reference coordinates")
                players[key] = (*point, alive == "1", fight == "1")
            except ValueError as exc:
                raise ValueError(f"Reference line {reader.line_num} — {exc}") from exc

    if not samples or any(len(group) != len(roster) for group in samples.values()):
        raise ValueError("Include all ten champions at every reference time")
    times = np.array(sorted(samples), dtype=np.int64)
    rows = np.array([[samples[t][key] for key in roster] for t in times])
    return times, rows[:, :, :2], rows[:, :, 2].astype(bool), rows[:, :, 3].astype(bool)


def _roster(table):
    summary = summarize(table)
    return [(p["team"], p["champion"]) for p in summary["players"]]


def _align(table, times):
    """Keep the entire reference grid, including times outside this export."""
    rows = table.sort_by(
        [("video_ms", "ascending"), ("team", "ascending"), ("champion", "ascending")]
    )
    grid = rows["video_ms"].to_numpy()[::10]
    inside = (times >= grid[0]) & (times <= grid[-1])
    index = np.searchsorted(grid, times[inside])
    if not np.array_equal(grid[index], times[inside]):
        raise ValueError("Reference time inside the export is off the sample grid. Check alignment.")

    def align(column, fill, dtype):
        out = np.full((len(times), 10), fill, dtype=dtype)
        out[inside] = rows[column].to_numpy().reshape(-1, 10)[index]
        return out

    xy = np.stack([align(name, np.nan, float) for name in ("x", "z")], axis=-1)
    confidence = align("confidence", 0, rows["confidence"].to_numpy().dtype)
    source = align("source", "outside", object)
    return xy, confidence, source


def _reference_support(times, alive, fight):
    """Count endpoints and complete one-second paths independently of the export."""
    horizons = (1, 2, 3, 5, 10)
    result = {}
    paths = alive.copy()
    for seconds in range(1, max(horizons) + 1):
        # Work backwards from each end time. A missing intermediate sample
        # rules out longer paths ending here but may still allow an endpoint pair.
        wanted = times - seconds * 1000
        start = np.searchsorted(times, wanted)
        paired = times[start] == wanted
        endpoints = alive & paired[:, None] & alive[start]
        paths &= endpoints
        if seconds in horizons:
            fighting = fight[start]
            result[f"{seconds}s"] = dict(
                time_pairs=int(paired.sum()),
                endpoints=int(endpoints.sum()),
                paths=int(paths.sum()),
                fight_start_endpoints=int((endpoints & fighting).sum()),
                fight_start_paths=int((paths & fighting).sum()),
            )
    return result


def _confidence_summary(stats):
    return dict(
        accuracy=stats["returned_accuracy"],
        mean=stats["mean_confidence"],
        brier=stats["brier"],
        log_loss=stats["log_loss"],
        ece=stats["ece"],
    )


def evaluate(table, reference, *, baseline=None, block_seconds=None):
    """Compare aligned exports, optionally resampling blocks anchored at video time zero."""
    if block_seconds is not None:
        if baseline is None:
            raise ValueError("--block-seconds requires a baseline export")
        if (
            isinstance(block_seconds, bool) or not isinstance(block_seconds, (int, np.integer))
            or block_seconds <= 0
        ):
            raise ValueError("Use a positive integer for --block-seconds")
        block_seconds = int(block_seconds)
    roster = _roster(table)
    teams = [team for team, _ in roster]
    times, target, alive, fight = _references(reference, roster)
    if not alive.any():
        raise ValueError("No living reference positions")
    xy, confidence, source = _align(table, times)
    if block_seconds is not None:
        # Sparse annotations may be minutes apart. Never infer duration from row number.
        blocks = np.zeros_like(times)
        if block_seconds <= times[-1] // 1000:
            blocks = times // 1000 // block_seconds
    if baseline is not None:
        if _roster(baseline) != roster:
            raise ValueError("Baseline and candidate must have the same roster")
        before, before_confidence, _ = _align(baseline, times)
        shared = np.isfinite(before).all(-1) & np.isfinite(xy).all(-1)
    hits = np.linalg.norm(xy - target, axis=-1) <= 450

    def report(mask):
        if not mask.any():
            return None
        result = score(xy, target, mask, alive=alive, teams=teams, by_match=True)
        result["groups"] = group_score(xy, target, mask)
        if baseline is not None:
            result["paired"] = paired_score(before, xy, target, mask)
            if block_seconds is not None:
                result["paired"]["interval"] = dict(
                    block_seconds=block_seconds,
                    shared_log_loss=paired_loss_interval(
                        before, xy, target, mask, blocks, before_confidence, confidence
                    ),
                    **paired_interval(before, xy, target, mask, blocks),
                )
            common = shared & mask
            old_loss = new_loss = None
            if common.any():
                old_loss = calibration(before, target, common, before_confidence)["log_loss"]
                new_loss = calibration(xy, target, common, confidence)["log_loss"]
            result["paired"]["shared_confidence"] = dict(
                count=int(common.sum()), baseline_log_loss=old_loss, candidate_log_loss=new_loss
            )
        c = calibration(xy, target, mask, confidence)
        result["confidence"] = dict(**_confidence_summary(c), bins=c["bins"])
        result["by_source"] = {}
        result["confidence_by_source"] = {}
        for label in ("detected", "interpolated", "held", "missing", "unavailable", "outside"):
            selected = mask & (source == label)
            result["by_source"][label] = dict(
                count=int(selected.sum()), correct=int((hits & selected).sum())
            )
            if label in ("detected", "interpolated", "held"):
                summary = None
                if selected.any():
                    stats = calibration(xy, target, selected, confidence)
                    summary = dict(returned=stats["returned"], **_confidence_summary(stats))
                result["confidence_by_source"][label] = summary
        return result

    return dict(
        reference_ticks=len(times),
        reference_support=_reference_support(times, alive, fight),
        all=report(alive),
        clusters=report(cluster_mask(target, alive, teams)),
        fight=report(fight),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="A complete RiftTrace Parquet export")
    parser.add_argument("reference", type=Path, help="CSV with all ten players per reference time")
    parser.add_argument("--baseline", type=Path, help="Compare against an earlier Parquet export")
    parser.add_argument(
        "--block-seconds", type=int,
        help="Estimate 95%% intervals for coverage and shared log loss vs --baseline.",
    )
    parser.add_argument(
        "--json", action="store_true",
        help="Include reference path counts, nearby errors and confidence by source",
    )
    args = parser.parse_args(argv)
    try:
        baseline = None
        if args.baseline is not None:
            with pq.ParquetFile(args.baseline) as file:
                baseline = file.read()
        with pq.ParquetFile(args.export) as file:
            result = evaluate(
                file.read(), args.reference, baseline=baseline, block_seconds=args.block_seconds
            )
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
        return

    print("Correct within 450 units, including missed positions")
    for key, title in (("all", "All living"), ("clusters", "Clusters"), ("fight", "Annotated fights")):
        row = result[key]
        if row is None:
            continue
        g = row["groups"]
        print(
            f"{title:<18} {row['correct']}/{row['eligible']} ({row['coverage']:.1%})"
            f"   Missing {row['eligible'] - row['returned']}"
            f"   Fully correct ticks {g['all_correct']}/{g['ticks']}"
        )
        if "paired" in row:
            pair = row["paired"]
            print(
                f"  Baseline {pair['baseline_correct']}/{pair['eligible']}"
                f"   Gained {pair['gained']}   Lost {pair['lost']}"
                f"   Change {100 * pair['coverage_change']:+.2f} percentage points"
            )
            if "interval" in pair:
                interval = pair["interval"]
                bounds = "unavailable"
                if interval["lower"] is not None:
                    bounds = (
                        f"{100 * interval['lower']:+.2f} to {100 * interval['upper']:+.2f}"
                        " percentage points"
                    )
                print(
                    f"  95% block interval {bounds}"
                    f"   Contributing blocks {interval['contributing_blocks']}/{interval['blocks']}"
                )
            shared = pair["shared_confidence"]
            if shared["count"]:
                print(
                    f"  Shared returns {shared['count']}"
                    f"   Log loss   Baseline {shared['baseline_log_loss']:.4f}"
                    f"   Candidate {shared['candidate_log_loss']:.4f}"
                )
                if "interval" in pair:
                    loss = pair["interval"]["shared_log_loss"]
                    bounds = "unavailable"
                    if loss["lower"] is not None:
                        bounds = f"{loss['lower']:+.4f} to {loss['upper']:+.4f} nats"
                    print(
                        f"  Log loss change {loss['log_loss_change']:+.4f} nats"
                        f"   95% block interval {bounds}"
                        f"   Contributing blocks {loss['contributing_blocks']}/{loss['blocks']}"
                    )
            else:
                print("  Shared returns 0   Log loss unavailable")
    c = result["all"]["confidence"]
    if c["mean"] is not None:
        print(
            f"Returned positions only   Mean confidence {c['mean']:.1%}"
            f"   Observed accuracy {c['accuracy']:.1%}"
            f"   Log loss {c['log_loss']:.4f}"
        )


if __name__ == "__main__":
    main()
