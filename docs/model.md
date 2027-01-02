# RiftTrace model card

RiftTrace is an offline tracker for standard 5v5 League of Legends spectator footage. It estimates champion locations from a stable minimap, ten champion portraits and their team assignments. It does not require a telemetry feed.

## What ships

- **Model** — a 987,592-parameter PyTorch network with a shared visual backbone, portrait encoder, recurrent spatial memory and a crop identification head.
- **Checkpoint** — [rifttrace.pt](../rifttrace/rifttrace.pt), containing only the model state and architecture configuration. The loader uses `weights_only=True` and requires an exact parameter match.
- **Training history** — the base model trained on 12,000 synthetic clips. The recurrent stage started from that checkpoint and trained on 1,440 synthetic sequences of four steps. The identification stage used 168,960 synthetic crops with overlapping portraits. Rendering used team rings, champion art and map backgrounds. No match position labels were used to train this checkpoint. The release covers inference. The training pipeline and artwork are outside this release.
- **Integrity** — SHA-256 `7da023b624770dab1f9b2243b29850fdfda5ef80ad52258ccda6d22390828abb`.

## From video to a track

1. [Locate](../rifttrace/auto_roi.py) the bottom-right minimap against a map template, or use a manual crop. Build a median background from the recording.
2. [Decode](../rifttrace/fast_decode.py) at 10 Hz. Filter non-game imagery. A detector clip uses frames 300 ms before and after its center. If a rejected or skipped frame separates a neighbor from the center, the clip repeats the center on that side. This applies even to a single rejected tick.
3. [Match](../rifttrace/engine.py) visual features to ten champion portraits. The identity model uses both the cropped image and the team. If opponents overlap in one minimap cell, evaluate the crop separately for each side. Update spatial memory and a bank of recent icon appearances.
4. [Track](../rifttrace/tracking.py) candidates over the sequence using Viterbi decoding. Resolve competing claims to the same icon within each team. Tracking and gap refinement discard a proposal if any of its values are nonfinite. Other proposals for the same champion remain eligible.
5. Optionally [recover gaps](../rifttrace/recovery.py). Reject brief jumps, interpolate between plausible anchors up to ten seconds apart, or hold a nearby point for at most 1.4 seconds. A second pass favors anchors with a score of at least 0.48. Rejected frames break interpolation.

The output uses a 0–14,870 coordinate range. X increases eastward. Z increases northward. Timestamps are milliseconds from the beginning of the video, including any offset selected with `--start`. Sampling at 2 Hz keeps every fifth row per player after 10 Hz tracking.

### Finding repeated replay badges

Find a frame where the replay indicator is fully visible. Draw a tight rectangle around the static lettering. Leave out the game scene, animated borders and any logo that also appears during live play.

For example, suppose the badge appears at video second 320, starting 180 pixels from the left and 12 pixels from the top. It measures 216 pixels wide by 76 pixels high. To check a minute of video, run

```sh
python -m rifttrace.replays game.mp4 --at 320 --roi 180 12 216 76 --start 300 --end 360
```

Use the original video resolution for the rectangle. Omit `--start` and `--end` for the whole file. Repeat `--at` for other designs in the same rectangle. Scan again with a different rectangle if the badge moves.

If another recording uses the same badge at the same pixel location, you can reuse an example from it. This command reads the badge at second 320 of `game-one.mp4` and searches the first ten minutes of `game-two.mp4`.

```sh
python -m rifttrace.replays game-two.mp4 --example-video game-one.mp4 \
  --at 320 --roi 180 12 216 76 --end 600
```

Every `--at` refers to the example recording. The scan window and suggested exclusions refer to the recording being searched. Check that the rectangle covers the same artwork in both videos. A sponsor change or a resized overlay can cause missed matches.

The scanner prints suggested `--exclude` arguments in video seconds. It leaves your video and tracks untouched. Review both ends of every match before copying any arguments into the tracking command below. A graphic can appear late, disappear early or accompany a split screen with a live minimap. A missing match gives no assurance that the footage is live.

The scan compares grayscale crops at 10 Hz using normalized cross-correlation. It requires at least 15 gray levels of standard deviation in each crop and a correlation of at least 0.85 for five consecutive samples. It joins qualifying runs separated by up to three samples. This detects recurring artwork and cannot determine which game time the minimap shows.

### Finding gaps in the live overlay

Some replays have a different sponsor graphic or no replay badge at all. If a small, static part of the scoreboard disappears during replays, use it as a reference. Pick a symbol that stays in place throughout live play. Keep the clock digits, scores and player names outside the rectangle.

Suppose a symbol is visible at second 120, at pixel (948, 24) in a 1920 × 1080 recording. To review the next five minutes, run

```sh
python -m rifttrace.replays game.mp4 --live-at 120 --roi 948 24 24 36 --start 120 --end 420
```

Each output line contains two video times in seconds. For example, `207.1 227.8` means the symbol disappeared at 207.1 and the gap ends just before 227.8. Review the main minimap and any inset at those times. A missing symbol can also mean a scoreboard redesign, an animation or a cut to a player camera. If the whole window appears missing, check your example and crop first.

Repeat `--live-at` for alternative live designs in the same spot. A frame must miss **all** examples to count toward a gap. The same half-second minimum and three-sample joining rule apply. You can use `--example-video` with this mode. Run `--at` separately to find replay badges. Only badge scans print suggested `--exclude` arguments.

#### Checking two scoreboard symbols

If an animation sometimes hides one team logo, use the other logo as a second check. Choose a time when both are visible. For example, to check two 32 × 32 symbols on opposite sides of a scoreboard, run

```sh
python -m rifttrace.replays game.mp4 --live-at 120 \
  --roi 640 24 32 32 --second-live-roi 1248 24 32 32 \
  --start 300 --end 420 --review-dir review
```

Each symbol is compared with its own examples. A sample counts toward a gap only when **both symbols are absent**. The scanner combines the two checks before applying the duration and joining rules. It reads the scan window once per rectangle. Choose symbols that disappear together during a replay. A persistent sponsor logo can hide a real gap.

Review images show both crops from the same frame. With `--json`, the second rectangle appears in `second_live_roi_xywh`. This option works only with `--live-at`.

### Reviewing candidates side by side

Use a new directory for each scan. This example saves one local image per gap in the live overlay.

```sh
python -m rifttrace.replays game.mp4 --live-at 120 --roi 948 24 24 36 \
  --start 120 --end 420 --review-dir review
```

Open `review/review-0001.jpg` to inspect the first candidate. The left column shows the full frame. The right column enlarges the rectangle you selected. Compare the start, middle and end with the surrounding frames. The scanner omits before or after samples when the interval reaches the scan boundary. The header shows the candidate range and each row shows the decoded video time in seconds.

Check the game clock and look for a smaller live view inside the replay. A transition can cover the overlay while the minimap stays visible. Scrub the original video to settle the exact boundaries.

The same option works with `--at`. Even with `--example-video`, images come from the recording being scanned. Printed times and suggested exclusions stay unchanged. With no candidates, the scanner creates no directory. Keep the JPEGs private if the footage is private.

### Reviewing candidates in code

Use `--json` with either scan to collect intervals for review. You can save the images and the report in one pass.

```sh
python -m rifttrace.replays game.mp4 --live-at 120 --roi 948 24 24 36 \
  --start 120 --end 420 --review-dir review --json > candidates.json
```

For one gap, the report might look like this.

```json
{
  "kind": "live_overlay_gap",
  "review_required": true,
  "roi_xywh": [948, 24, 24, 36],
  "intervals": [{"start_s": 207.1, "end_s": 227.8}]
}
```

Badge scans use `"kind": "badge_match"`. Each interval includes its start and stops before its end. Times refer to the scanned video, even with a separate example recording. An empty list means the scan found no candidates. Review the footage before excluding any time from tracking.

### Checking one frame at a time

When a replay keeps the minimap on screen, the scoreboard can provide a second clue. Pick a fixed symbol you saw earlier during live play. This example assumes OpenCV frames at the same resolution and uses the rectangle from the previous example.

```python
import cv2
import numpy as np
from rifttrace.replays import OverlayMatcher

def symbol(frame):
    crop = frame[24:60, 948:972]
    return cv2.cvtColor(cv2.resize(crop, (32, 32)), cv2.COLOR_BGR2GRAY)

matcher = OverlayMatcher(np.stack([symbol(earlier_live_frame)]))
if not matcher.matches(symbol(current_frame)):
    print("Check the scoreboard and minimap")
```

Use an array of grayscale crops shaped `(examples, height, width)` on a 0–255 scale. For a batch of crops with the same dimensions, `matcher.match(crops)` returns one Boolean per frame. A match against any example is enough. Use separate matchers for different locations.

The matcher checks the current crop immediately. The video scanner waits for a sustained run and joins nearby intervals. If a prediction must use only information available at that moment, choose examples from earlier footage and keep the raw frame decisions. A match alone cannot confirm that the game clock is current.

### Marking known replays

Use the video player's timeline, including when you set `--start`. This example tracks the minute beginning at 300 seconds, with two replay intervals.

```sh
rifttrace game.mp4 examples/roster.json --icons assets --map assets/map11.png \
  --start 300 --end 360 --exclude 315 327.5 --exclude 341 346 --estimate-gaps --out minute.parquet
```

The first interval includes 315.0 seconds and ends just before 327.5. Overlaps are allowed. RiftTrace marks these samples unavailable before building detector clips. They cannot supply observations or temporal neighbors, and interpolation stops at each gap. Export timestamps remain unchanged at either sampling rate. Each excluded row has null coordinates, zero confidence and source `unavailable`. Keep these rows in all-time scoring.

Exclusions also affect calibration. RiftTrace samples the automatic crop and median background from unmarked footage across the recording. The live minimap gate samples only unmarked footage between `--start` and `--end`. If a replay dominates the recording, marking it can change predictions elsewhere.

Use a constant frame rate recording with a known frame count. Calibration maps source frame numbers to seconds using that rate. If no calibration frames remain or too few usable crops survive, the run stops with an error. Check the interval boundaries and include enough live footage for calibration.

The recording still supplies the initial crop, background and gate calibration. Choose a window with some usable minimap footage. If no live frames remain, extraction reports an error.

### Experimental path refinement

`--refine-gaps` includes the recovery step above. The [refinement pass](../rifttrace/refinement.py) runs at 10 Hz before output sampling. It takes three steps.

1. Estimate the direction of travel from up to six consecutive reliable detections on each side of a straight interpolation. Use these directions to bend the estimated path.
2. Look for weak peaks supported by five consecutive frames on the same champion channel. Exclude points within 240 units of a direct observation. Spread a correction within the gap for at most 1.5 seconds.
3. Search for a route between the two detections. Dynamic programming can skip candidates and penalizes sudden jumps. Blend at most 60% of the displacement toward a supported route, with a 300-unit cap on this final step. With insufficient evidence the earlier estimate stands.

The search stops at rejected frames. It changes only interpolated coordinates. Direct observations, holds, unknown positions, scores and confidence bands stay intact. The bands describe the original recovery evidence and have not been recalibrated for this mode. A confident icon match does not verify that the broadcast is live.

## Confidence

The confidence field estimates the chance of being within 450 units of the correct champion. It uses coarse bands by source and score, informed by the two development games. It has no independent calibration study yet. Scores for interpolation decay with gap duration. Holds decay with distance in time. Zero confidence accompanies absent coordinates.

Observed hit rates for returned positions with recovery enabled are shown below. Bins include the lower bound.

| Confidence | Game A | Game B |
| --- | ---: | ---: |
| Below 0.70 | 54.2% of 1,486 | 56.1% of 1,554 |
| 0.70 to below 0.90 | 77.9% of 1,522 | 76.9% of 1,482 |
| 0.90 and above | 98.4% of 15,172 | 99.3% of 13,650 |

Do not infer that a champion is visible, alive or moving solely from an estimate. For manual review, check source and confidence together. An estimate can be especially misleading during a dash, death, recall or teleport.

### Reviewing an export

Run `python -m rifttrace.summary paths.parquet` to find intervals worth watching again. The report needs only a complete, single-game export. To review one fight, add `--start 720 --end 735`. These are absolute video seconds, even if tracking started partway through the recording. The report includes the start and stops before the end. Omit either bound to extend to that edge of the export.

The report validates the full export before selecting samples. All counts and gap lengths refer to the selected samples. A window without samples raises an error. In Python, pass the same bounds to `summarize`.

```python
import pyarrow.parquet as pq

from rifttrace.summary import summarize

report = summarize(pq.read_table("paths.parquet"), start=720, end=735)
print(report["all_detected"], report["all_returned"], report["samples"])
for player in report["players"]:
    gap = player["longest_missing"]
    if gap:
        print(player["champion"], gap["first_ms"] / 1000, gap["last_ms"] / 1000)
```

The command's `--json` option returns the same fields. Each timestamp counts once toward `samples`, including unavailable frames. A timestamp counts toward `all_returned` if every champion has a position, and toward `all_detected` if all ten came from detections. This includes every roster slot regardless of whether the champion was alive. Neither count measures correctness.

For each player, add `detected`, `interpolated`, `held` and `missing` to the shared `unavailable_samples` to recover the full sample count. The text table combines interpolations and holds as estimates. Mean confidence includes only returned positions. It cannot tell you how often those positions were correct.

Each gap gives the first and last sampled timestamps, both inclusive. Ties go to the earliest gap. An unavailable frame ends a player's missing run. Check `longest_unavailable` separately for the longest interruption across all champions. An absent interval or a mean with no returns appears as `null` in JSON. Times use video milliseconds in JSON and video seconds in the text table.

Keep every row, including rows with null positions. The command checks that each timestamp has the same ten champions and that timestamps are spaced at 100 or 500 ms. It cannot detect a missing beginning or end, or tell whether the minimap shows live play.

### Checking confidence on your own footage

With independently labeled positions, you can check whether a group of predictions marked 90% is correct about nine times out of ten. Align timestamps and player order first. Keep missing predictions in the arrays. This synthetic example has one hit, one error and one miss.

```python
import numpy as np

from rifttrace.metrics import calibration

reference = np.array([[[500, 500], [1500, 500], [2500, 500]]])
predicted = np.array([[[600, 500], [2100, 500], [np.nan, np.nan]]])
eligible = [[True, True, True]]
confidence = [[0.95, 0.70, 0.0]]

report = calibration(predicted, reference, eligible, confidence)
print(report["coverage"])           # 1/3 of eligible positions were correct
print(report["returned_accuracy"])  # 1/2 of returned positions were correct
print(report["bins"][-1])          # Confidence from 0.90 through 1.00
```

The event is a position within 450 units of the correct champion. Only returned positions have probabilities to evaluate. Report coverage alongside these measures.

| Field | How to read it |
| --- | --- |
| `mean_confidence` | Compare with `returned_accuracy` to see whether predictions are too confident on average. |
| `brier` | Mean squared difference between confidence and the hit indicator. Lower is better. |
| `log_loss` | Mean negative natural log of the probability assigned to the observed outcome. Lower is better. A confident mistake costs more than an uncertain one. |
| `ece` | Expected calibration error. Average the absolute confidence gap in each bin, weighted by the number of returns in that bin. |
| `bins` | Ten equal intervals with sample counts, mean confidence and observed accuracy. Each includes its lower edge. Only the last includes its upper edge. |

For log loss, a correct position with confidence 0.9 contributes −ln(0.9), about 0.105. An incorrect one contributes −ln(0.1), about 2.303. The calculation floors the probability of the observed outcome at `1e-12` so a wrong prediction with absolute certainty still gives a finite value. With no returns, log loss is undefined (`None`).

Empty bins have a count of zero and undefined rates (`None`). Check sample counts before interpreting a bin. Repeat with separate masks for detections, estimates and crowded moments to see where a pooled result hides errors.

### How wide should the uncertainty circle be?

An 80% radius is a prediction about distance. Across many returned positions, roughly four in five reference points should fall inside their circles. The engine exports confidence at a fixed distance. If you also have predicted radii, use `radius_score` to test them on separate games.

```python
import numpy as np
from rifttrace.metrics import radius_score

predicted = [[[300, 400], [100, 0], [np.nan, np.nan]]]
reference = [[[0, 0], [0, 0], [0, 0]]]
eligible = [[True, True, True]]
radii = [[500, 100, np.nan]]
report = radius_score(predicted, reference, eligible, radii, level=0.8)
print(report["returned_coverage"])  # 1.0, both returned positions are on the boundary
print(report["coverage"])           # 2/3, the missing position counts against coverage
print(report["coverage_at_450"])    # 1/3, only the second player is within 450 units
```

Supply one radius for the entire run or a `[time, champion]` array with a finite, nonnegative radius for every eligible return. Compare `returned_coverage` with the requested level. Check `eligible` and `returned` alongside it, especially during fights.

Wider circles cover more ground. Compare their `mean_radius` and `quantile_loss` on the same returned samples at the same level. At 80%, falling short by 100 units costs 80 and overshooting by 100 costs 20. Lower average loss is better. With no returns, these two fields and `returned_coverage` are `None`.

## Evaluation

The table records the [original release](https://github.com/koimari/rifttrace/tree/fb5e43d). It predates the correction to team-specific crop scoring. The checkpoint is unchanged. Recheck the results on your own recordings before relying on them.

The standalone CLI processed two spectator recordings using the synthetic checkpoint, the roster, local portraits and automatic crop detection. The recovery results below use `--estimate-gaps`. A game window was supplied in video seconds. Scoring used previously established clock offsets and one-second reference ticks after export. The two games were used repeatedly during development, including for selecting recovery settings. They are regression checks. A new league, overlay or recording needs independent evaluation.

| Measure | Game A | Game B |
| --- | ---: | ---: |
| Decoded frames at 10 Hz | 21,000 | 18,420 |
| Accepted frames | 20,612 | 17,751 |
| All living champion samples | 18,887 | 17,843 |
| Outside the accepted frames | 441 | 717 |
| Eligible on accepted frames | 18,446 | 17,126 |
| Correct without recovery | 15,193 | 13,706 |
| Correct with recovery | 16,917 | 15,566 |
| Correct detections with recovery | 13,898 / 14,195 | 12,606 / 12,762 |
| Correct interpolations | 2,906 / 3,713 | 2,815 / 3,606 |
| Correct holds | 113 / 272 | 145 / 318 |
| Missing after recovery | 266 | 440 |
| Correct in clusters | 3,506 / 4,487 | 3,730 / 4,994 |
| Swap proxy without → with recovery | 2.03% → 3.46% | 1.92% → 3.91% |
| Swap proxy in clusters with recovery | 12.57% | 12.74% |
| CLI processing on RTX 3050 Laptop, 6 GB | 146 s | 142 s |
| Peak PyTorch CUDA allocation | 1.34 GB | 1.34 GB |

A hit requires a prediction within 450 units of the right champion. Coverage divides hits by eligible samples including every miss. The all-time result uses all living reference samples, including unavailable footage, window edges and filtered frames. A cluster has at least two other living players within 675 units or three within 1,800, regardless of side. The swap proxy counts misses within 450 units of another living champion divided by all returned positions. It can include localization errors.

### Scoring another game

Freeze the recording, roster, game window and clock alignment before evaluation. Save the predictions before opening reference positions. Use a separate game for tuning.

```sh
python -m rifttrace.evaluate paths.parquet reference.csv
python -m rifttrace.evaluate paths.parquet reference.csv --json
```

Check whether estimates are as reliable as detections. In the JSON report, each scored group (`all`, `clusters` and `fight`) has a `confidence_by_source` table. Compare `mean` with `accuracy` for each of `detected`, `interpolated` and `held`. A source with no samples in the group has a null entry.

For example, a mean of 0.80 and accuracy of 0.60 for held positions means the tracker overestimated their accuracy by 20 percentage points. Check `returned` before drawing conclusions from a small group. Each entry also includes `log_loss`, `brier` and `ece`. These measures cover returned positions only. Use `by_source` to count missing, unavailable and out-of-window samples.

Use the header in [examples/reference.csv](../examples/reference.csv). Its coordinates illustrate the format. Replace them with independent annotations from your recording. You can score selected timestamps. Each one requires ten rows, in any order.

| Column | Meaning |
| --- | --- |
| `video_ms` | Integer milliseconds from the start of the recording. Convert the game clock to video time first. |
| `team`, `champion` | Match the roster exactly, including capitalization. |
| `alive` | Use 1 for a living player or 0 for a dead player. Only living players are scored. |
| `x`, `z` | Independent map coordinates in game units. For a dead player you may leave both blank. |
| `in_fight` | Optional. Use 1 for a living fighter and 0 otherwise. Omit this column if you have no fight annotations. |

The export must be complete and can be in any row order. Inside its time range, every annotated timestamp must match an exported timestamp exactly. A reference between samples raises an error. Annotations before the first or after the last exported timestamp count as misses. The report also counts missing positions and unavailable frames as failures. It scores only the timestamps you supply, so a handful of annotations cannot establish whole-game accuracy.

**All living** is the primary score. **Annotated fights** uses your `in_fight` flags. **Clusters** uses [connected groups](#finding-crowded-moments) of at least three living champions per side within a chain of 2,000-unit links. This differs from the historical crowd definition in the table above. A fully correct tick requires every selected player at that timestamp to be correct. Empty subsets are omitted in text and appear as `null` in JSON.

The JSON report includes counts by source, the fraction of returns near the wrong player (`swap_rate`), and [confidence statistics](#checking-confidence-on-your-own-footage) on returned positions only. A nearby player can indicate an identity error or an inaccurate coordinate. The check includes all living neighbors, even when scoring only fighters.

For custom subsets, use [metrics.score](../rifttrace/metrics.py) with two aligned arrays shaped `[ticks, champions, 2]` and a Boolean eligibility mask. Fill missing predictions with NaN. Run it once with every living champion and once with the live-frame subset. Report both denominators.

Use `True` or `False` for every entry in the eligibility and living-player masks. Numeric zeros and ones also work. Resolve unknown mask values before scoring. For example, a missing prediction for a living champion still needs `eligible=True` and NaN coordinates. Fixed-distance comparisons require a single finite, nonnegative radius.

### Can I score a full path?

Read `reference_support` in the evaluator’s JSON report. It counts what your annotations cover at 1, 2, 3, 5 and 10 seconds. If you have ten living players at 0 and 5 seconds and no annotations between them, the `5s` entry has one time pair, ten endpoints and zero paths.

| Field | What it counts |
| --- | --- |
| `time_pairs` | Pairs of annotated video timestamps exactly the requested duration apart. |
| `endpoints` | Player windows with the same champion alive at both ends. |
| `paths` | Those windows with a living reference for that champion at every one-second step from the start. |
| `fight_start_endpoints`, `fight_start_paths` | The corresponding player windows marked `in_fight` at the start. Both are zero if the column is absent. |

Every timestamp can start a window, so windows can overlap. Missing predictions and the export’s time range leave these counts unchanged. Check game-clock continuity, replays and cuts separately before scoring a forecast. Even a complete sequence of video timestamps can span a pause.

### Scoring a teamfight

Keep all ten champions in the arrays. For example, a support in a fight might be mistaken for a nearby teammate who is outside the fight. Use `eligible` to select whose predictions to score and `alive` to tell the swap check which reference positions to consider.

```python
from rifttrace.metrics import score

# alive and in_fight have shape [ticks, champions].
eligible = alive & in_fight & live_frame[:, None]
report = score(predicted, reference, eligible, alive=alive)
print(report["coverage"], report["swap_rate"])
```

Here `live_frame` is a one-dimensional array with one flag per tick. Only eligible players contribute to coverage and only their returned positions enter the swap rate. Supply finite reference positions for every living champion. If you omit `alive`, the swap check considers only eligible players, which can undercount errors when scoring a subset.

### Whose position was nearby?

When an icon disappears in a crowd, the tracker can follow a nearby player. To inspect these errors, pass the team labels in the same order as the champion axis. For example, if your arrays have all five blue players first, use

```python
teams = ["blue"] * 5 + ["red"] * 5
report = score(predicted, reference, eligible, alive=alive, teams=teams)
print(report["error_proximity"])
```

Each incorrect **returned** position counts once. The four counts sum to `returned - correct`. Missing positions still count against coverage.

| Field | Living players within the scoring radius |
| --- | --- |
| `teammate_only` | One or more teammates and no opponents |
| `opponent_only` | One or more opponents and no teammates |
| `both` | At least one player from each team |
| `neither` | No other player |

Proximity alone cannot establish an identity swap. A late estimate or a broadcast replay can also place the prediction near someone else.

### Did two tracks trade places?

The evaluator includes `nearby_errors` in each scored group with `--json`. A living player outside the group can explain proximity, but their track cannot confirm a reciprocal or duplicate match in that group.

Pass `by_match=True` to inspect the errors behind `swap_rate`. In this example, the first two tracks trade places. The third follows the fourth player, whose own track stays correct.

```python
from rifttrace.metrics import score

reference = [[[0, 0], [1000, 0], [2000, 0], [3000, 0]]]
predicted = [[[1000, 0], [0, 0], [3000, 0], [3000, 0]]]
report = score(predicted, reference, [[True] * 4], by_match=True)
print(report["nearby_errors"])
# {'reciprocal': 2, 'duplicate': 1, 'ambiguous': 0, 'unresolved': 0}
```

The counts sum to the number of incorrect returns within the scoring radius of another living player. Each player contributes at most one count per timestamp.

| Field | What the coordinates show |
| --- | --- |
| `reciprocal` | Each of two players is uniquely near the other's reference position. A pair contributes two errors. |
| `duplicate` | The estimate is uniquely near a player whose own estimate is correct. |
| `ambiguous` | More than one living player is within the radius. |
| `unresolved` | Exactly one player is nearby, but their estimate is missing, outside the scoring subset or supports neither pattern. |

These patterns help you choose frames to review. They cannot establish why a track went wrong. Pass `alive` when scoring a subset so a nearby player outside it can still make a match ambiguous.

### Did gap recovery help?

Compare two exports from the same recording against one reference. Put the new run first.

```sh
python -m rifttrace.evaluate refined.parquet reference.csv --baseline paths.parquet --json
```

The two exports must have the same roster. Each aligns independently to the reference by video time. If one export starts later or ends earlier, it gets a miss for every living player outside its window. Use matching windows to isolate a change in tracking.

Read `paired` under `all`, `clusters` or `fight`. A gain is a position only the new run got right. A loss is one only the baseline got right. The transition table uses baseline outcomes as rows and new outcomes as columns. For example, `missing.misplaced` counts gaps filled with a wrong position. The CLI prints the change in percentage points. JSON gives `coverage_change` as a fraction. Confidence and source summaries describe the new run.

Compare log loss under `paired.shared_confidence`. This uses just the positions that both runs returned. Each run is scored against the reference using its own coordinates and confidence. If the baseline returned eight positions and the new run returned ten, the shared comparison uses eight. The new run's `confidence.log_loss` uses all ten. Always read the shared count alongside the full accuracy and missing counts.

For a custom comparison in Python, align the timestamps and champion order first. Keep missing rows as pairs of NaNs. Choose the eligible players independently of either export.

```python
import numpy as np

from rifttrace.metrics import paired_score

reference = np.array([[[1000, 500], [2000, 500], [3000, 500]]])
baseline = np.array([[[np.nan, np.nan], [2020, 500], [np.nan, np.nan]]])
candidate = np.array([[[1010, 490], [2700, 500], [2200, 500]]])
report = paired_score(baseline, candidate, reference, [[True, True, True]])
print(report["gained"], report["lost"])                  # 1 1
print(report["coverage_change"])                         # 0.0
print(report["transitions"]["missing"]["misplaced"])     # 1
```

Both runs get one of three positions right. Recovery finds the first player, loses the second and fills the third gap with an incorrect position. The net change alone hides all three changes.

Read `transitions[before][after]` from baseline to candidate. Each eligible player at each tick counts once. The three states are `correct` (within the radius), `misplaced` (returned outside it) and `missing` (no finite position). The nine counts sum to `eligible`. Multiply `coverage_change` by 100 for the change in percentage points. Use the same comparison on a fighter mask to check for regressions in combat.

### Does the gain depend on one fight?

Ten missed champions during the same fight can share a single cause. To see how sensitive the comparison is to a few moments, resample whole minutes of the recording.

```sh
python -m rifttrace.evaluate refined.parquet reference.csv --baseline paths.parquet --block-seconds 60
```

Choose a positive whole number of seconds before inspecting errors. Blocks start at video time zero. With 60-second blocks, annotations at 59.9 and 60.0 seconds belong to different blocks. Only blocks containing reference timestamps enter the resampling. A minute with annotations but no living fighters can contribute to the overall result while adding no fight observations.

Read both 95% intervals as candidate minus baseline. A range spanning zero is consistent with a tie on the sampled blocks. A single contributing block gives no interval.

| Change | Who counts | Better result | JSON bounds |
| --- | --- | --- | --- |
| Accuracy | Every eligible player, including misses | Positive | `paired.interval` in fractions |
| Log loss | Players with a position from both runs at that timestamp | Negative | `paired.interval.shared_log_loss` in nats |

The text report expresses accuracy changes in percentage points. Each run's log loss uses its own confidence and whether its own position was within 450 units of the right player. For example, a minute in which only the candidate finds players contributes to the accuracy interval and contributes no shared predictions to the log loss interval. With no shared predictions the change in loss is undefined. Always check the return counts alongside the intervals.

To test a change to confidence alone, freeze the coordinates and use separate games to fit and evaluate the adjustment. Check that the shared count equals the number of returned positions. Coverage should stay fixed. Compare the log loss interval for annotated fights with the interval for all living players.

For custom boundaries or entire games, use `paired_interval` and `paired_loss_interval` with one integer block ID per tick. Keep both runs and every champion together when resampling.

```python
import numpy as np

from rifttrace.metrics import paired_interval, paired_loss_interval

# Four one-minute blocks, two labeled ticks per minute and two champions.
seconds = np.array([0, 1, 60, 61, 120, 121, 180, 181])
reference = np.full((8, 2, 2), 1000.0)
eligible = np.ones((8, 2), dtype=bool)
baseline = reference.copy()
candidate = reference.copy()
baseline[:2] = np.nan       # Four misses together
candidate[-1] = np.nan      # Two misses in a later block
report = paired_interval(baseline, candidate, reference, eligible, seconds // 60)
print(report["coverage_change"])       # 0.125 or +12.5 percentage points
print(report["lower"], report["upper"])  # Includes zero

loss = paired_loss_interval(
    baseline, candidate, reference, eligible, seconds // 60,
    baseline_confidence=np.full((8, 2), 0.8),
    candidate_confidence=np.full((8, 2), 0.9),
)
print(loss["shared"])                   # 10 positions, all correct in both runs
print(round(loss["log_loss_change"], 4))  # -0.1178 nats
```

Each of 5,000 draws samples the original number of blocks with replacement. The accuracy calculation divides the net change in hits by the sampled eligible count. The loss calculation divides the summed loss differences by the sampled shared count. The default seed is 71. Each calculation skips draws with a zero denominator. Check `valid_draws` and `contributing_blocks` alongside the percentile bounds. The bounds are `None` when fewer than two blocks contribute.

Four blocks illustrate the calculation but give little evidence about consistency. Minute blocks describe variation within the supplied footage. To study variation between games, assign a unique block ID to each independent game and report individual game scores too.

### Finding crowded moments

If you have reference positions but no fight annotations, `cluster_mask` can find moments when the two teams come together. It links living champions at most 2,000 units apart and selects groups with at least three players from each team. A chain of neighbors can connect players farther apart than 2,000 units. A dead champion cannot connect two groups.

This example has a 3v3 near the river. Four other players are far away. The tracker misses one player in the group.

```python
import numpy as np

from rifttrace.metrics import cluster_mask, group_score, score

teams = ["blue"] * 5 + ["red"] * 5
reference = np.array([[
    [6500, 7300], [6800, 7500], [6900, 7000], [1200, 9000], [2000, 1000],
    [8000, 7500], [8200, 7400], [8150, 7900], [13000, 6000], [9000, 13000],
]], dtype=float)
alive = np.ones((1, 10), dtype=bool)
crowded = cluster_mask(reference, alive, teams)
predicted = reference.copy()
predicted[0, 1] = np.nan

if crowded.any():
    players = score(predicted, reference, crowded, alive=alive, teams=teams)
    print(players["correct"], players["eligible"])  # 5 6
    print(group_score(predicted, reference, crowded)["all_correct"])  # 0
```

Set `min_per_team=5` to require a connected 5v5. Use `max_distance` to change the link distance independently of the 450-unit scoring radius. When several groups qualify, the mask includes all of them and `group_score` counts the tick once. With no qualifying groups the mask is all false.

Proximity alone can include a standoff or a rotation. To focus on moments near a kill, intersect the mask with an independently annotated time window, for example `crowded & near_kill[:, None]` with one Boolean per tick. Build the mask once from the references and reuse it across runs so that a missed detection never removes a difficult player from the evaluation.

### Was every fighter in the right place?

If four of five fighters are located correctly, player coverage is 80% for that tick. A coach checking the spacing of all five players still lacks a complete view. Use `group_score` to count ticks where **every** eligible player is within 450 units of their own reference position.

```python
import numpy as np

from rifttrace.metrics import group_score

reference = np.array([[[1000, 500], [2000, 500]], [[1100, 500], [2100, 500]]])
predicted = np.array([[[1020, 505], [1990, 510]], [[1090, 505], [np.nan, np.nan]]])
fighters = [[True, True], [True, True]]
report = group_score(predicted, reference, fighters)
print(report["all_correct"], report["ticks"])  # 1 of 2 ticks
print(report["coverage"])                      # 0.5
```

Choose the fighter mask from independent annotations. Keep missing predictions in the arrays. Ticks with no selected players are skipped. Each remaining tick counts once, including ticks with a single fighter. An empty selection raises `ValueError`.

`all_returned` counts ticks with a position for everyone, including estimates and incorrect positions. `all_correct` requires every player to pass the distance test. Divide that count by `ticks` to get group `coverage`. Check `by_size` for the same measures at each observed group size. If two champions are very close, both can pass the distance test even when their identities are reversed.

### Did the whole route match?

Two traces can reach the same destination by different paths. Use `route_score` to check whether each champion stayed within the radius at **every sampled step**. Here both endpoints match, but one route misses a turn.

```python
import numpy as np

from rifttrace.metrics import route_score

reference = np.array([
    [[1000, 500], [1000, 1000], [1500, 1000]],
    [[2000, 500], [2000, 1000], [2500, 1000]],
])
predicted = reference.copy()
predicted[1, 1] = [2500, 500]
report = route_score(predicted, reference, [True, True])
print(report["by_step"][-1]["correct"])  # 2 correct endpoints
print(report["all_correct"])             # 1 complete route
print(report["coverage"])                # 0.5
```

Stack one champion and time window per row. The axes are **route, step, coordinate**. Align the video timestamps and sample spacing before comparing runs. Supply one eligibility flag per route based on the reference. Report any exclusions, such as windows without enough follow-up. Keep missing predictions as pairs of NaNs, including at the start of a route.

`all_returned` counts routes with finite predictions at every step. `all_correct` counts those within the radius throughout. In `by_step`, each entry gives the number returned and correct at that step, plus `correct_through`, the number correct from the first step through that step. A later match cannot erase an earlier miss. This score measures agreement at the supplied times. It cannot verify movement between samples.

To check confidence, pass one probability per route. It should measure the chance of matching **every** sampled position. A model can be confident about each endpoint and still be uncertain about the turn between them.

```python
report = route_score(predicted, reference, [True, True], confidence=[0.8, 0.4])
print(report["returned_accuracy"])           # 0.5
print(round(report["mean_confidence"], 2))    # 0.6
print(round(report["returned_log_loss"], 3))  # 0.367
```

These three fields describe complete predictions. They are `None` when no complete route was returned. Check `coverage` alongside them because missing paths still count as misses there. Log loss uses natural logarithms and lower values are better.

### Comparing several possible routes

Suppose a forecast offers two paths through the river. One gets the turn right and the other gets the destination right. A successful forecast needs a **single path** that matches every sampled step.

```python
import numpy as np

from rifttrace.metrics import ranked_route_score

reference = np.array([[[1000, 500], [1000, 1000], [1500, 1000]]])
options = np.array([[
    [[1000, 500], [1000, 1000], [1000, 1000]],
    [[1000, 500], [1500, 500], [1500, 1000]],
    [[1000, 500], [1000, 950], [1500, 950]],
]])
report = ranked_route_score(options, reference, [True])
print([row["correct"] for row in report["by_budget"]])  # [0, 0, 1]
```

Supply paths in forecast order with axes **route, option, step, coordinate**. Fix their order before checking the reference. The reference and eligibility flags are the same as for `route_score`. Leave a missing option in place as NaNs. Missing and duplicate options each consume a slot.

At each option count, `returned` counts starts with at least one complete path and `correct` counts starts with at least one successful path. Each start counts once. Compare `coverage` at equal numbers of options and on identical starts. Only the first row measures the first choice. Later rows give an upper bound if you could always choose the best of those options. This helper evaluates forecasts you supply. RiftTrace currently reconstructs recorded movement.

To score confidence in a set of paths, give the probability that **at least one** of the first *k* paths succeeds. The example below assigns 25% to the first path, 40% to either of the first two and 70% to any of the three.

```python
report = ranked_route_score(options, reference, [True], confidence=[[0.25, 0.40, 0.70]])
print([round(row["returned_log_loss"], 3) for row in report["by_budget"]])
# [0.288, 0.511, 0.357]
```

Use one row per start and one column per option count. Confidence must stay level or increase once a complete path is available. Similar paths can succeed together, so adding their individual probabilities can overstate the chance of a match. Compare confidence and accuracy at the same option count.

### How well do forecasts follow moving players?

Choose one horizon, such as two seconds. Give `endpoint_score` one predicted final position per champion and time window. Align the reference paths to the same players. Include the starting and final positions. The function ignores intermediate samples, so you can use sparse labels.

```python
from rifttrace.metrics import endpoint_score

reference = [
    [[1000, 500], [1700, 500]],  # moved 700 units
    [[2000, 500], [2600, 500]],  # moved 600 units
    [[3000, 500], [3100, 500]],  # ended near the start
]
predicted = [[1600, 500], [None, None], [3000, 500]]
report = endpoint_score(predicted, reference, [True] * 3, confidence=[0.8, 0, 0.9])
print(report["coverage"])                # 2/3 overall
print(report["moving"]["coverage"])      # 1/2 for movers
print(report["near_start"]["coverage"])  # 1/1 near the start
```

The `moving` group ends at least 450 units from its reference start. A player who leaves and finishes less than 450 units from the start belongs to `near_start`. Use [departure scoring](#will-the-player-leave-this-area) to count excursions.

A forecast succeeds within 450 units of the correct endpoint. Missing forecasts count against coverage. Only returned points enter `returned_accuracy`, `mean_confidence` and `returned_log_loss` (natural logs). Omit confidence if your model only gives coordinates. Empty groups return `None`. Use the reference displacement for evaluation only, after saving predictions.

### Did the forecast get both the movement and the destination right?

A predicted point can be close enough to count as a hit even when the model predicts the player will stay near the start. To check both decisions, supply your model's probability of finishing at least 450 units from the start. Use the same three routes as above.

```python
report = endpoint_score(
    predicted, reference, [True] * 3, movement_probability=[0.3, 0.9, 0.1]
)
movers = report["moving"]
print(movers["correct"])                   # 1 correct location
print(movers["movement"]["correct"])       # 1 correct movement call
print(movers["movement"]["both_correct"])  # 0 were correct on the same route
print(report["movement"]["both_coverage"]) # 1/3 overall
```

The first mover has a good endpoint but a movement probability below 0.5. The second has a correct movement call and no endpoint. Only the player who stayed close to the start passes both checks.

The optional `movement` section appears overall and in each nonempty group. A probability of 0.5 or higher predicts a move. Use NaN for a missing call. Movement `accuracy` and `both_coverage` include all eligible routes in the group. `both_returned` counts routes with a movement call and a position. Movement `returned_log_loss` scores every issued movement probability in nats, even when the location is missing. The separate `confidence` argument still refers to endpoint hits.

With `ranked_endpoint_score`, give one movement probability per route. It stays fixed as the number of endpoint options increases.

#### Comparing models that skip different routes

Choose a single movement rate from separate development games at the same forecast horizon. Pass it as `movement_fallback` to either endpoint scorer. Keep it fixed across models, including when you compare movers or players who stayed near the start.

```python
report = endpoint_score(
    predicted, reference, [True] * 3,
    movement_probability=[0.3, 0.9, float("nan")],
    movement_fallback=0.4,  # Example development rate
)
m = report["movement"]
print(m["returned_log_loss"])  # Two issued calls
print(m["log_loss"])           # All three routes, using 0.4 for the missing call
print(m["baseline_log_loss"])  # All three routes, using 0.4 every time
```

Lower loss is better. All three scores use natural logs and floor the probability of the observed outcome at 1e-12. A missing call still scores zero for movement accuracy and joint accuracy, even when the fallback favors the right answer.

### Does a second endpoint help?

Use `ranked_endpoint_score` to compare an ordered list of destinations for the same player and time. You need only the start and end reference positions. Use `ranked_route_score` instead when every intermediate point must also match.

```python
import numpy as np
from rifttrace.metrics import ranked_endpoint_score

reference = [
    [[1000, 500], [1800, 500]],
    [[1000, 500], [1100, 500]],
]
options = [
    [[1000, 500], [1750, 500]],
    [[1100, 500], [np.nan, np.nan]],
]
report = ranked_endpoint_score(
    options, reference, [True, True], confidence=[[0.4, 0.8], [0.9, 0.9]]
)
first, both = report["by_budget"]
assert first["correct"] == 1 and both["correct"] == 2
assert first["moving"]["correct"] == 0 and both["moving"]["correct"] == 1
```

Supply coordinates in **route, option, coordinate** order. Each row of `by_budget` uses the first *k* options. A route earns one hit if any of those options lands within 450 units. Missing and repeated points take up a slot. Report the first choice separately and compare alternatives at equal budgets.

Optional confidence has shape **route, option**. Entry *k* gives the probability that at least one of the first *k* points hits. Two nearby forecasts can both hit, so adding their individual probabilities can double-count the same outcome. Supply nondecreasing values from the first returned point onward. Only routes with a return at that budget enter the natural-log loss. Every eligible route contributes to coverage.

### Will the player leave this area?

Use `departure_score` when a model gives the probability that a player will move at least 450 units from their starting point within a fixed horizon. A player who crosses the boundary and comes back still counts. Supply a reference path with the start and every later sample up to the horizon. At 1 Hz, three points cover two seconds.

```python
from rifttrace.metrics import departure_score

reference = [
    [[1000, 500], [1450, 500], [1100, 500]],  # left and came back
    [[2000, 500], [2100, 500], [2200, 500]],  # stayed nearby
    [[3000, 500], [3200, 500], [3600, 500]],  # left at the final sample
]
probability = [0.8, 0.1, float("nan")]
report = departure_score(probability, reference, [True, True, True], by_class=True)
print(report["accuracy"])  # 2/3
print(report["recall"])    # 1/2 of actual departures
print(report["by_class"]["stay"]["recall"])  # 1/1 of actual stays
print(report["balanced_accuracy"])  # (1/2 + 1) / 2 = 0.75
```

Choose eligible routes from complete reference data before looking at the predictions. Set the probability to NaN for a missing forecast. Probabilities of 0.5 or more predict a departure. Missing calls count as incorrect even if the player stays nearby.

Compare `log_loss` on all eligible routes with `returned_log_loss` on calls only. For a missing call, the full score uses `fallback=0.5` by default. You can supply a fixed departure rate estimated on separate training games. Use the same fallback for both runs. Both scores use natural logs and a floor of `1e-12` on the probability of the observed outcome. Lower is better.

**Check both departures and stays.** If nine of ten players leave, predicting departure every time scores 90% accuracy while missing the only stay. Balanced accuracy gives each group equal weight, so this forecast scores 50%.

With `by_class=True`, the `departure` and `stay` entries group routes by what actually happened. Each reports eligible, returned and correct counts, recall and both log losses. A missed call lowers recall for its group. If either group is absent, balanced accuracy is `None`. The default report keeps its original fields.

This measures the probability of movement. Use [route accuracy](#did-the-whole-route-match) to check where the player went.

### Can I trust a 20% chance of departure?

Among similar forecasts near 20%, roughly one player in five should leave. Check this on games held out from training. Use the same reference paths and eligibility mask as above.

```python
report = departure_score(probability, reference, [True, True, True], reliability=True)
stats = report["reliability"]
print(report["returned"], report["eligible"])  # 2 of 3
for group in stats["bins"]:
    if group["count"]:
        print(group["count"], group["mean_probability"], group["event_rate"])
```

The ten bins span 0 to 1 in steps of 0.1. A boundary value enters the higher bin, with 1 included in the last bin. Compare the mean forecast with the observed departure rate in each bin. Check counts first. The two calls above illustrate the output and are too few to assess calibration.

- `ece` averages the absolute gap in each bin, weighted by its share of calls. A small value can hide errors in rare teamfights. Score those separately.
- `brier` averages the squared error between each probability and its binary outcome. Lower is better.

Both metrics use returned probabilities only. Missing forecasts still reduce accuracy and the fallback still enters full log loss. With no returns, both metrics are `None`.

**Is the player still at least 450 units away at the end?** Supply just the start and final point of each complete reference path and probabilities trained for that event. A player who goes out and comes back now counts as a stay. Keep the same eligible routes for the comparison.

### Does the model rank likely departures higher?

Imagine two players with departure probabilities of 0.4 and 0.1. Only the first one leaves. The model ranked them correctly, but neither probability reached the 0.5 decision threshold. Add `ranking=True` to check whether the scores distinguish movers from players who stay nearby.

```python
report = departure_score(probability, reference, [True, True, True], ranking=True)
ranked = report["ranking"]
print(report["returned"], report["eligible"])  # 2 of 3 forecasts returned
print(ranked["prevalence"])                     # 0.5 on those two calls
print(ranked["average_precision"])              # 1.0
print(ranked["roc_auc"])                        # 1.0
```

- **Average precision** weights precision at each distinct score by the increase in recall. Compare it with the departure rate among returned calls (`prevalence`). A constant forecast scores exactly that rate.
- **ROC AUC** measures how often a departure receives a higher score than a stay. Ties earn half credit. A constant forecast scores 0.5.

Both metrics use only returned probabilities. Missing forecasts still reduce accuracy, and the log loss fallback never enters the ranking. If the returned set lacks either departures or stays, both metrics are `None`. Check `departures` and `stays` in the ranking report before comparing small groups such as fighters. Compare models on the same returned routes and report any difference in coverage separately.

### Did the new forecast improve across games?

Compare two sets of probabilities on the same routes with `paired_departure_interval`. Give all routes from a game the same integer ID. The bootstrap samples games together with all their routes and both predictions. This keeps teammates and overlapping forecasts together. Games with more eligible routes contribute more to the score.

```python
from rifttrace.metrics import paired_departure_interval

routes = [
    [[0, 0], [450, 0], [0, 0]],  # left and came back
    [[0, 0], [100, 0], [200, 0]],
    [[0, 0], [300, 0], [600, 0]],
]
comparison = paired_departure_interval(
    baseline=[0.25, float("nan"), 0.75],
    candidate=[0.5, 0.1, float("nan")],
    reference=routes,
    eligible=[True, True, True],
    blocks=[4, 4, 7],
)
print(comparison["accuracy"]["change"])  # +1/3
print(comparison["shared"])              # 1 route with both forecasts
```

All changes are candidate minus baseline. Higher accuracy and lower log loss are better.

| Result | Routes included | Missing forecast |
| --- | --- | --- |
| `accuracy` | All eligible | Incorrect |
| `log_loss` | All eligible | Uses the same `fallback` for both models |
| `shared_log_loss` | Both models returned a probability | Excluded |

Each result has a `change` and a 95% interval from `lower` to `upper`. With one contributing game the bounds are `None`. With zero, the change is also `None`. The two games above illustrate the API. Use many independent held-out games before drawing conclusions about generalization.

### How likely is each departure time?

Use `departure_time_score` to evaluate a distribution over the **first** sample at least 450 units from the starting point. At 1 Hz over two seconds, each forecast has three probabilities in this order.

| Column | Outcome |
| --- | --- |
| 0 | The player stays less than 450 units from the start at both samples. |
| 1 | The player reaches the boundary at second 1, even if they return. |
| 2 | The player first reaches the boundary at second 2. |

```python
import numpy as np
from rifttrace.metrics import departure_time_score

reference = [
    [[0, 0], [450, 0], [0, 0]],
    [[0, 0], [100, 0], [500, 0]],
    [[0, 0], [100, 0], [200, 0]],
]
probability = [[0.1, 0.8, 0.1], [0.1, 0.6, 0.3], [np.nan] * 3]
report = departure_time_score(probability, reference, [True] * 3, fallback=[0.5, 0.2, 0.3])
assert report["correct"] == 1 and report["returned"] == 2
assert report["accuracy"] == 1 / 3
```

Both returned forecasts favor movement. Only the first gets the time right. The largest probability wins, with ties going to the lowest column. An all-NaN forecast counts as a miss. Full log loss uses the probability of the observed column, here 0.8, 0.3 and the fallback 0.5. Returned log loss uses just the first two. Both use natural logs.

Estimate the fallback on development data or use the default uniform distribution. Keep only complete reference paths. For a shorter horizon, add all probability beyond the cutoff to column zero before scoring. To evaluate whether a departure happens at any point, pass the sum of columns 1 onward to `departure_score`. The most likely single time can differ from the binary decision.

### When did the player move?

Use `movement_score` to compare the timing of two events. **Departure** is the first sample at least 450 units from the path's own starting point. **Arrival** is the first visit to a different cell that lasts for two consecutive samples. The map has ten rows and ten columns of 1,487 units each. Arrival time is the first of those two samples.

Here the predicted player leaves on time but heads to a different cell.

```python
from rifttrace.metrics import movement_score

reference = [[[1000, 500], [1450, 500], [1500, 500], [1600, 500]]]
predicted = [[[1000, 500], [1450, 500], [3000, 500], [3100, 500]]]
report = movement_score(predicted, reference, [True], tolerance=0)
print(report["departure"]["correct"])  # 1
print(report["arrival"]["correct"])    # 0
```

Use the same route arrays as for `route_score`, including the start and at least two subsequent steps. Sample at equal intervals. The default tolerance is one step, which means one second on a 1 Hz track and 100 ms at 10 Hz. A player starting near a cell boundary can enter a new cell before leaving the starting radius. Check the route score alongside timing to catch a misplaced start.

For each event, `precision` divides correct predictions by calls and `recall` divides them by reference events. A zero denominator gives `None`. An arrival needs the correct cell as well as the right time. A late call or a wrong cell misses the event. Only a call with no reference event counts toward `false_events`.

Leave gaps as NaNs. An incomplete prediction makes no calls and receives no credit for an absent event. It stays in `eligible`, and its reference events still count toward recall. Check `all_returned` for complete paths and `correct_absences` for complete paths that correctly predict no event.

### Did the whole trace match?

Use `trace_score` to check the path and event timing together. A player can stay within the position tolerance at every sample and still cross the departure threshold one step late.

```python
from rifttrace.metrics import trace_score

reference = [
    [[0, 500], [450, 500], [900, 500]],
    [[0, 500], [100, 500], [200, 500]],
]
predicted = [
    [[0, 500], [449, 500], [900, 500]],
    [[0, 500], [100, 500], [200, 500]],
]
report = trace_score(predicted, reference, [True, True], confidence=[0.3, 0.8])
assert report["route_correct"] == 2
assert report["timing_correct"] == 1
assert report["correct"] == 1
assert report["coverage"] == 0.5
```

Use equally spaced samples with a start and at least two later positions. `route_correct` requires every position, including the start, to be within 450 units. `timing_correct` requires [departure and arrival](#when-did-the-player-move) at the exact reference steps and arrival in the correct cell. If an event never occurs, the prediction must also omit it. Only traces passing both checks contribute to `correct`.

A gap anywhere in a prediction counts as a miss in `coverage`. Compare `returned` with `eligible` before interpreting `returned_accuracy`. The optional confidence is one probability per trace that **all** checks pass. A final position alone can be right even when the trace fails. Use NaN for missing predictions. `mean_confidence` and `returned_log_loss` (nats) cover complete predictions only.

### How likely was the right destination at the right time?

Use `arrival_score` when a forecast assigns probabilities to several possible destinations and arrival times. A five-second forecast sampled once per second has **401 outcomes**. The player can enter any of 100 cells at seconds 1 through 4, or make no confirmed arrival. The last sample can confirm entry at second 4.

Here the player enters cell 1 at second 1 and stays there through second 2. The forecast gave that outcome a 70% chance.

```python
import numpy as np
from rifttrace.metrics import arrival_score

reference = [[[1000, 500], [1500, 500], [1600, 500],
              [1700, 500], [1800, 500], [1900, 500]]]
p = np.zeros((1, 401))
p[0, 0] = 0.30  # no confirmed arrival
p[0, 2] = 0.70  # second 1, cell 1
report = arrival_score(p, reference, [True])
print(report["correct_arrivals"])      # 1
print(round(report["log_loss"], 3))    # 0.357
```

For each route, include the start in the sample count `T`. Supply `1 + 100 * (T - 2)` probabilities summing to one. Reserve column 0 for no confirmed arrival. For entry at step `s`, use column `1 + 100 * (s - 1) + cell`. Compute `cell = min(x // 1487, 9) + 10 * min(z // 1487, 9)` in integer map coordinates.

The most probable column must match exactly. Ties favor the lowest column. Read `correct_arrivals` alongside `correct_absences` to see how often a model wins by predicting no arrival. For a timing tolerance on a single predicted path, use [movement_score](#when-did-the-player-move).

Leave a missing row entirely NaN. It counts against accuracy and contributes to `log_loss` through a fixed `fallback` vector. By default every column has equal probability, so no arrival gets just 1/401 in this example. For comparisons, estimate one fallback on separate training games and reuse it across models. Both losses use natural logs with a probability floor of `1e-12`. The `returned_log_loss` excludes missing rows and is `None` when all are missing.

## Short clips

By default the first and last three frames of a recording or selected time window are unavailable. On a six-second clip, that removes 10% of the samples before tracking starts. To run the detector on those frames too, add `--include-edges`.

```sh
rifttrace game.mp4 examples/roster.json --icons assets --map assets/map11.png --start 120 --end 126 --include-edges --out play.parquet
```

When a neighbor 300 ms away falls outside the window, the detector sees the current frame in its place. This repeats an input image only. Output times stay unchanged, and excluded replays remain unavailable. You can use the option independently of gap recovery. At 2 Hz the engine still processes the full 10 Hz sequence before sampling the output.

Extra context at the beginning can change later tracking decisions. Check short clips against the video, especially where icons overlap. Confidence bands are unchanged and have no separate calibration for these frames.

## Limits

- A broadcast replay can preserve the minimap while showing earlier action. Check the scoreboard, clock and replay indicator before using a track for event timing. Retain these failures in the all-time denominator.
- Player POV and fog of war hide opponents. Leave gap recovery off for these recordings. Even detected positions can be false positives.
- CPU inference can be slow. The engine buffers candidates for the selected window and uses RAM proportional to its length. Split multi-game recordings before use.
- The tracker uses future evidence, including full-recording background estimation. Never use offline tracks as causal inputs to a live forecast without rebuilding them from the video prefix.
