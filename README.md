# RiftTrace

**Turn a League of Legends recording into ten time-stamped champion paths.**

RiftTrace reads the minimap in a spectator VOD and writes one row per champion every 100 or 500 milliseconds. Each position comes with a confidence estimate and a record of how it was obtained. Inference runs locally.

[Quickstart](#quickstart) · [Benchmarks](#benchmarks) · [VOD accuracy](#accuracy) · [Reading a trace](#reading-a-trace) · [Model card](docs/model.md) · [Contributing](CONTRIBUTING.md)

![Two example paths cross. Solid segments are detected positions and a dashed segment marks an estimate during an overlap.](docs/traces.svg)

## Quickstart

Use a spectator recording of one game with a stable, visible minimap. You need Python 3.10 or newer, FFmpeg and ffprobe on your PATH. Python 3.12 is the tested version. CUDA speeds up full games. The CPU path works for short checks.

```sh
git clone https://github.com/koimari/rifttrace.git
cd rifttrace
python -m pip install .
```

The **987,592-parameter checkpoint** ships with the package. Edit [examples/roster.json](examples/roster.json) to match your game. Use five Data Dragon champion IDs per side, such as `LeeSin` and `MonkeyKing`.

```sh
python -m rifttrace.assets examples/roster.json
rifttrace game.mp4 examples/roster.json --icons assets --map assets/map11.png --out paths.parquet
```

The first command downloads the map and portraits from Riot. The second reads the local recording. No match ID or game telemetry is required.

| To… | Use |
| --- | --- |
| Check one minute of video | `--start 300 --end 360` in video seconds |
| [Include the first and last 300 ms](docs/model.md#short-clips) | `--include-edges` repeats the current frame when a neighbor is outside the clip |
| [Keep replays out of calibration and tracking](docs/model.md#marking-known-replays) | `--exclude 315 327.5` in video seconds. Repeat for each replay. |
| Sample twice per second | `--hz 2` |
| Specify a minimap manually | Replace `--map assets/map11.png` with `--roi X Y WIDTH HEIGHT` in pixels |
| Estimate gaps between observations | Add `--estimate-gaps` for spectator recordings |
| Follow turns when icons overlap | Use `--refine-gaps` instead of `--estimate-gaps` (experimental) |

### Choosing a recovery mode

By default, RiftTrace leaves gaps in the track. Use `--estimate-gaps` to interpolate between observations or briefly hold a nearby position. If a player turns while their icon is obscured, a straight line can cut across the turn. Try `--refine-gaps` to check nearby visual evidence and adjust that path.

```sh
rifttrace game.mp4 examples/roster.json --icons assets --map assets/map11.png --refine-gaps --out refined.parquet
```

Both recovery modes use later frames. Use them only on spectator recordings. Refined positions keep the `interpolated` label and the original confidence band. A smoother path can still follow the wrong player.

## Reading a trace

Start by checking which champions have the longest gaps. This command reads the Parquet file locally and prints one line per champion. It separates missed icons from intervals when the whole minimap was unavailable.

```sh
python -m rifttrace.summary paths.parquet
```

Use the video times in the last column to review each gap. To inspect a fight from 12:00 to 12:15 in the recording, narrow the report to those 15 seconds.

```sh
python -m rifttrace.summary paths.parquet --start 720 --end 735
```

**All ten positions returned** includes estimates. **All ten detected** requires ten tracked icons at the same time. Both counts describe how much of the fight the tracker could see or reconstruct. Checking accuracy requires reference positions. Add `--json` for [counts and timestamps in a script](docs/model.md#reviewing-an-export).

When did the support leave lane? Where did the jungler enter the river? The `source` column helps you see which parts of the path are backed by visible icons.

```python
import pyarrow.parquet as pq

path = pq.read_table("paths.parquet", filters=[("champion", "=", "Leona")])
print(path.slice(0, 4).to_pylist())
```

An illustrative excerpt with gap recovery enabled follows. Coordinates use the in-game X/Z plane, with the origin at the bottom left. Video time is independent of the in-game clock.

| video_ms | team | champion | x | z | confidence | source |
| ---: | --- | --- | ---: | ---: | ---: | --- |
| 724000 | blue | Leona | 8420 | 5610 | 0.99 | detected |
| 724100 | blue | Leona | 8392 | 5644 | 0.95 | interpolated |
| 724200 | blue | Leona | 8364 | 5678 | 0.90 | detected |
| 724300 | blue | Leona | — | — | 0 | unavailable |

A **detected** position comes from a tracked icon. **Interpolated** positions use observations on both sides of a gap. **Held** positions reuse a nearby observation. **Missing** means no position was returned for that champion. **Unavailable** means the frame could not be used.

`confidence` is a coarse estimate of how often similar positions land within 450 game units of the correct champion. The export also includes `score`, the underlying tracking or recovery score. If you have reference positions, [check confidence on your own footage](docs/model.md#checking-confidence-on-your-own-footage).

## Benchmarks

**Six engine revisions. One checkpoint.** Each build runs on the same generated inputs on CPU. Missing positions count as errors. The labels below each graph are [Git commit IDs](benchmarks/README.md#results-by-revision).

<p align="center">
  <img src="benchmarks/crossings.svg" width="410" alt="Synthetic crossing accuracy rose from 93.42% to 94.31% with gap refinement and 99.31% with clip edges included.">
  <img src="benchmarks/turns.svg" width="410" alt="Accuracy on hidden turns rose from 58.93% to 95.06% with gap refinement.">
  <img src="benchmarks/middle.svg" width="410" alt="During the middle three seconds of each crossing, accuracy rose from 93.67% to 97.25% and then held steady.">
  <img src="benchmarks/loss.svg" width="410" alt="During overlap, log loss fell from 0.1716 to 0.1149 nats and edged up to 0.1150 in the final build. Lower is better.">
  <img src="benchmarks/crops.svg" width="410" alt="Agreement with separate crop scoring rose from 50% to 100% after the team identity fix.">
  <img src="benchmarks/cuts.svg" width="410" alt="Correctly isolated detector clips rose from 50% to 100% after the short-cut fix.">
</p>

**Where did the gains come from?** Gap refinement recovered 43 more positions during the crossings. The latest build added another 240 by processing the first and last three frames of each clip. Accuracy in the middle stayed at 1,167 of 1,200. Short clips give the edges unusually high weight.

**How reliable was the confidence score?** The orange charts cover the same 1,200 positions during overlap. Every build returned all of them. Log loss penalizes confident mistakes. It fell from 0.1716 to 0.1149 nats with gap refinement, then rose slightly to 0.1150 with edge processing.

The crossing test enables opt-in recovery, refinement and edge processing as each becomes available. Accuracy changes are in percentage points (pp) from the first build, using unrounded counts. The crossing and overlap accuracy charts start at 92% and 90%. See [real recordings](#accuracy) for a separate evaluation.

[Results by revision](benchmarks/README.md#results-by-revision) · [Reproduce on CPU](benchmarks/README.md#reproduce-the-results) · [Raw counts](benchmarks/results.json)

## Accuracy

A missing position counts as a failure. A correct position must be within **450 game units of the right champion**. These original release results come from two development games sampled against one-second reference ticks, before the fix for overlapping opponents.

| Correct positions | Game A | Game B |
| --- | ---: | ---: |
| Direct tracking on live frames | 82.4% | 80.0% |
| With gap recovery on live frames | **91.7%** | **90.9%** |
| With recovery in crowds | 78.1% | 74.7% |
| With recovery across all reference ticks, including cuts | 89.6% | 87.2% |

The recovery rows use `--estimate-gaps`. Both games informed development, so these scores do not establish accuracy on new footage or for the experimental refinement. Gap recovery can assign a position to the wrong champion. It is **off by default**. [See counts, failure modes and evaluation protocol](docs/model.md#evaluation).

### Test your own recording

If you have independent positions for a few timestamps, put them in a CSV using the [example format](examples/reference.csv). Include all ten champions at each timestamp. You can mark the players in a fight with `in_fight`.

```sh
python -m rifttrace.evaluate paths.parquet reference.csv
```

The [report](docs/model.md#scoring-another-game) counts misses and scores annotated fights separately. Add `--json` to compare confidence with accuracy for detections, interpolations and held positions. You can also [check whether two tracks traded places](docs/model.md#did-two-tracks-trade-places).

Before testing a forecast, [check how many paths you can score](docs/model.md#can-i-score-a-full-path). Two annotations five seconds apart let you check the destination. To check the route, you also need the four seconds in between.

For movement forecasts, [check whether players who leave get higher scores](docs/model.md#does-the-model-rank-likely-departures-higher). This is useful in teamfights, where a model can miss a departure even when it ranks that player first.

Did gap recovery help? [Compare two runs](docs/model.md#did-gap-recovery-help) on the same players and timestamps. The report shows positions gained and lost, including during fights. It also compares log loss where both runs returned a position. Lower is better, with a steep penalty for confident mistakes.

```sh
python -m rifttrace.evaluate refined.parquet reference.csv --baseline paths.parquet
```

Add `--block-seconds 60` to [check whether one fight drives the gain](docs/model.md#does-the-gain-depend-on-one-fight). The comparison resamples whole minutes and reports separate intervals for accuracy and log loss. Higher accuracy and lower log loss favor the new run.

If your model predicts a margin of error for each position, [test its uncertainty circles](docs/model.md#how-wide-should-the-uncertainty-circle-be) alongside accuracy at 450 units.

For teamfight review, [find groups of nearby opponents](docs/model.md#finding-crowded-moments) or use your own fight annotations. Then [score the group together](docs/model.md#was-every-fighter-in-the-right-place). One missing or misplaced player counts against the entire tick.

**Check for broadcast replays before using a trace.** A replay can show a perfectly readable minimap from an earlier moment. The tracker can return a high-confidence position at the wrong game time. Compare the broadcast clock and replay indicator with the video timestamp.

If a replay badge repeats, [scan for it from one example](docs/model.md#finding-repeated-replay-badges). You can reuse a badge from an earlier game with the same overlay using `--example-video`. Review the suggested times, then [mark confirmed intervals](docs/model.md#marking-known-replays) with `--exclude`. Those rows stay in the export with null coordinates and zero confidence. Recovery leaves the intervals empty.

When replay graphics vary, [look for gaps in the live scoreboard](docs/model.md#finding-gaps-in-the-live-overlay) with `--live-at`. If an animation can hide one team logo, [check both logos](docs/model.md#checking-two-scoreboard-symbols) with `--second-live-roi`. Review the suggested times to check whether the minimap stayed live.

Add [`--review-dir review`](docs/model.md#reviewing-candidates-side-by-side) to either scan to save a JPEG per interval. Each image pairs video frames with a close-up of the overlay so you can spot transitions and split screens.

For a review queue, add [`--json`](docs/model.md#reviewing-candidates-in-code) to get start and end times in video seconds. If you already decode frames in Python, [check one frame at a time](docs/model.md#checking-one-frame-at-a-time) with `OverlayMatcher`.

To check movement between two points, [score the whole route](docs/model.md#did-the-whole-route-match) or [compare departure and arrival times](docs/model.md#when-did-the-player-move). A path can leave at the right time and still end up in the wrong part of the map.

## Research

RiftTrace currently reconstructs past movement. If you’re testing a forecast model, use only information available at prediction time. You can [check accuracy on moving players](docs/model.md#how-well-do-forecasts-follow-moving-players), [score the probability of leaving an area](docs/model.md#will-the-player-leave-this-area) or [compare ranked routes and their confidence](docs/model.md#comparing-several-possible-routes).

## License

The engine and included model weights are available under [Apache-2.0](LICENSE). Riot artwork and recordings are separate and are not distributed here.

RiftTrace is an independent project and is not endorsed by Riot Games. League of Legends is a trademark of Riot Games.
