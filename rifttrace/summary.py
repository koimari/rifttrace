"""Summarize a RiftTrace Parquet export without video or reference labels."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_COLUMNS = ["video_ms", "team", "champion", "source", "confidence", "x", "z"]
_SOURCES = ("detected", "interpolated", "held", "missing", "unavailable")


def _longest(mask, times):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    if not len(edges):
        return None
    runs = edges.reshape(-1, 2)
    first, stop = runs[np.argmax(runs[:, 1] - runs[:, 0])]
    return dict(first_ms=int(times[first]), last_ms=int(times[stop - 1]), samples=int(stop - first))


def summarize(table, *, start=0.0, end=None):
    """Count sources per champion and report the earliest longest missing run.

    Require a complete single-game export. A missing position is an explicit
    row. An absent row or timestamp would change the denominator. Validate
    the entire export before selecting [start, end) in absolute video seconds.
    """
    if (
        any(table.column_names.count(name) != 1 for name in _COLUMNS)
        or not len(table)
        or len(table) % 10
    ):
        raise ValueError("Expected a complete RiftTrace export with ten rows per sample")
    for name in ("team", "champion", "source"):
        dtype = table[name].type
        if not (pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
            raise ValueError(f"Expected text in {name}")
    rows = table.select(_COLUMNS).sort_by(
        [("team", "ascending"), ("champion", "ascending"), ("video_ms", "ascending")]
    )
    for name in _COLUMNS[:5]:
        if rows[name].null_count:
            raise ValueError(f"Missing values in {name}")
    if not pa.types.is_integer(rows["video_ms"].type):
        raise ValueError("Expected integer video timestamps in milliseconds")

    def array(name):
        return rows[name].to_numpy().reshape(10, -1)

    teams, names = array("team"), array("champion")
    if not (teams == np.repeat(["blue", "red"], 5)[:, None]).all():
        raise ValueError("Expected five champions on each team")
    if len(set(names[:, 0])) != 10 or not (names == names[:, :1]).all():
        raise ValueError("Expected the same ten distinct champions at every sample")
    if any(not isinstance(c, str) or not c.isascii() or not c.isalnum() for c in names[:, 0]):
        raise ValueError("Expected alphanumeric champion IDs")
    times = array("video_ms")[0]
    if times[0] < 0 or not (array("video_ms") == times).all():
        raise ValueError("Expected matching video times for all champions")
    hz = None
    if len(times) > 1:
        steps = np.diff(times)
        if steps[0] not in (100, 500) or not (steps == steps[0]).all():
            raise ValueError("Expected a regular 2 Hz or 10 Hz export without gaps")
        hz = 1000 // int(steps[0])

    source = array("source")
    if not np.isin(source, _SOURCES).all():
        raise ValueError("Unknown position source")
    unavailable = source == "unavailable"
    if not (unavailable == unavailable[:1]).all():
        raise ValueError("Unavailable timestamps must apply to every champion")
    returned = ~(unavailable | (source == "missing"))
    for name in ("x", "z", "confidence"):
        dtype = rows[name].type
        if not (pa.types.is_integer(dtype) or pa.types.is_floating(dtype)):
            raise ValueError(f"Expected numeric values in {name}")
    for name in ("x", "z"):
        values = array(name).astype(float)
        if not np.isfinite(values[returned]).all() or not np.isnan(values[~returned]).all():
            raise ValueError("Coordinates disagree with the position source")
    confidence = array("confidence").astype(float)
    if not ((confidence >= 0) & (confidence <= 1)).all() or confidence[~returned].any():
        raise ValueError("Expected confidence from 0 to 1 and zero on absent positions")

    if not np.isfinite(start) or start < 0 or (
        end is not None and (not np.isfinite(end) or end <= start)
    ):
        raise ValueError("Use finite video seconds with 0 <= start < end")
    # Compare in seconds. Multiplying a decimal boundary by 1000 and
    # truncating could silently include or drop an adjacent sample.
    seconds = times / 1000
    first = np.searchsorted(seconds, start)
    stop = len(times) if end is None else np.searchsorted(seconds, end)
    if first >= stop:
        raise ValueError("No samples in this window. Check the absolute video times.")
    times = times[first:stop]
    source = source[:, first:stop]
    confidence = confidence[:, first:stop]
    returned = returned[:, first:stop]
    unavailable = unavailable[:, first:stop]
    players = []
    for i, values in enumerate(source):
        p = confidence[i, returned[i]]
        players.append(
            dict(
                team=teams[i, 0],
                champion=names[i, 0],
                **{key: int((values == key).sum()) for key in _SOURCES[:-1]},
                returned=len(p),
                mean_confidence=float(p.mean()) if len(p) else None,
                longest_missing=_longest(values == "missing", times),
            )
        )
    return dict(
        samples=len(times),
        hz=hz,
        all_returned=int(returned.all(axis=0).sum()),
        all_detected=int((source == "detected").all(axis=0).sum()),
        unavailable_samples=int(unavailable[0].sum()),
        longest_unavailable=_longest(unavailable[0], times),
        players=players,
    )


def _span(run):
    if not run:
        return "-"
    start, last = run["first_ms"], run["last_ms"]
    if start == last:
        return f"{start / 1000:.3f}"
    return f"{start / 1000:.3f}-{last / 1000:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--start", type=float, default=0, help="First video second to include")
    parser.add_argument("--end", type=float, help="Stop before this video second")
    parser.add_argument(
        "--json", action="store_true", help="Print machine-readable counts and times"
    )
    args = parser.parse_args()
    try:
        with pq.ParquetFile(args.path) as file:
            report = summarize(file.read(), start=args.start, end=args.end)
    except (OSError, ValueError, pa.ArrowException) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print(f"Samples per player  {report['samples']}")
    print(
        f"All ten positions returned  {report['all_returned']}"
        f"   All ten detected  {report['all_detected']}"
    )
    print(
        f"Unavailable for all  {report['unavailable_samples']}"
        f"   Longest interval  {_span(report['longest_unavailable'])}"
    )
    print("Times are first and last sampled video seconds. Confidence covers returned positions.")
    print("Team  Champion          Detected  Estimated  Missing  Mean conf.  Longest missing")
    for p in report["players"]:
        confidence = p["mean_confidence"]
        label = "-" if confidence is None else f"{confidence:.1%}"
        estimates = p["interpolated"] + p["held"]
        print(
            f"{p['team']:<5} {p['champion']:<16} {p['detected']:>9} {estimates:>10}"
            f" {p['missing']:>8} {label:>11}  {_span(p['longest_missing'])}"
        )


if __name__ == "__main__":
    main()
