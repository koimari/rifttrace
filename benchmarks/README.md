# RiftTrace engine benchmarks

These tests measure changes in the public engine while holding the weights and inputs fixed. They run on CPU and generate every input locally. They use no match footage, game artwork, telemetry or network services.

[Version comparison](../README.md#benchmarks) · [Raw counts and environment](results.json) · [Original VOD evaluation](../docs/model.md#evaluation)

## Results by revision

Each column shows a count of successful samples except for log loss, where lower is better. Missing positions count against accuracy. Only returned positions enter log loss. The first five revisions returned 4,560 positions. The sixth returned all 4,800, so its loss also includes the clip edges.

| Engine | Change | Crossings / 4800 | Middle / 1200 | Log loss | Turns / 3360 | Crops / 320 | Cuts / 72 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`fb5e43d`](https://github.com/koimari/rifttrace/tree/fb5e43dce5f0bea9e806ba02276f9fc85fb4e5dd) | Initial release | 4484 | 1124 | 0.054785 | 1980 | 160 | 36 |
| [`047afab`](https://github.com/koimari/rifttrace/tree/047afaba1beb9fb7219f9c7e90e5ddb47a15aae6) | Gap refinement | 4527 | 1167 | 0.039861 | 3194 | 160 | 36 |
| [`03a288b`](https://github.com/koimari/rifttrace/tree/03a288bc50a2bc4d00527cdb7369c739db2554b9) | Team-specific crops | 4527 | 1167 | 0.039867 | 3194 | 320 | 36 |
| [`c1e6282`](https://github.com/koimari/rifttrace/tree/c1e628276e2976747136adb0b37a8dec7b3ce792) | Short cut isolation | 4527 | 1167 | 0.039867 | 3194 | 320 | 72 |
| [`791676c`](https://github.com/koimari/rifttrace/tree/791676c7d1a4d44e1670198c6c376280533978fa) | Replay-aware calibration | 4527 | 1167 | 0.039867 | 3194 | 320 | 72 |
| [`ccbf5b0`](https://github.com/koimari/rifttrace/tree/ccbf5b000fe697bb5319e3ca26de8a3bf554e708) | Clip edges | 4767 | 1167 | 0.038485 | 3194 | 320 | 72 |

The crop fix improved agreement with independent scoring while crossing accuracy stayed flat and log loss rose slightly. Replay-aware calibration had no effect because the fixtures provide a fixed live mask. With edge processing enabled, the detector reached all 240 previously unavailable samples. The middle three seconds still accounted for all 33 misses. The cards use the last tested snapshot for their headline values.

### Confidence during overlap

The log loss column above includes all returns. The orange cards use a fixed window so the last build gets no extra samples. Each build returned all ten players in frames 45 through 74 of each crossing. That gives 1,200 predictions for the same player positions across revisions.

| Revision | Correct within 450 | Log loss (nats) ↓ |
| --- | ---: | ---: |
| `fb5e43d` | 1,124 | 0.171606 |
| `047afab` | 1,167 | 0.114894 |
| `03a288b` | 1,167 | 0.114894 |
| `c1e6282` | 1,167 | 0.114894 |
| `791676c` | 1,167 | 0.114894 |
| `ccbf5b0` | 1,167 | 0.115049 |

Confidence estimates the chance of locating the right player within 450 units. A hit contributes `−ln(p)` and a miss contributes `−ln(1 − p)`, with the same probability floor as the full crossing test. Divide the sum of `middle_loss_sum` across clips by the total `middle_returned`. The chart generator rejects incomplete windows so a missing forecast cannot lower the reported loss.

## Reproduce the results

Use a full Git clone with the [project dependencies](../CONTRIBUTING.md#local-checks) installed. From the repository root, run

```sh
python benchmarks/run.py
```

This prints one JSON object for the working tree. To compare the six published snapshots, run

```sh
python benchmarks/history.py > local-results.json
```

The history command uses `git archive` to extract each pinned version of `rifttrace/` into a temporary directory and runs that code in a separate Python process. It leaves your checkout alone. The same benchmark script runs on every version. Allow several minutes. Small numerical differences across CPU libraries can affect decisions near a threshold.

## What each card measures

### Crossing paths

Four generated clips last 12 seconds each at 10 Hz. Ten circular icons approach the middle of a textured map in two groups, cross, then spread out. Seeds 11, 22, 33 and 44 determine the image texture, icon artwork, starting offsets and drawing order. All ten players remain eligible, including those hidden behind other icons.

The test supplies cropped images, the clean background and a fixed live mask. It runs the packaged checkpoint, candidate extraction, tracking and recovery. It bypasses video decoding, automatic map location and live-frame classification. The initial commit uses `--estimate-gaps` behavior. Later builds apply `--refine-gaps` and then `--include-edges` as they become available. These options are off by default.

- A hit is within 450 map units of the right player. All 4,800 player samples count, including the first and last three frames of every clip. Those frames make up 5% of each 12-second clip. In a 30-minute recording they represent only 0.033%.
- The middle three seconds of each clip contribute 1,200 of those samples. They test overlap without modeling combat.
- `return_loss_sum` sums binary natural-log loss for the 450-unit hit event on returned positions, using the exported confidence levels and a probability floor of 10⁻¹². Divide the sum across clips by total returns. Lower is better. Check the return count alongside this conditional metric.

### Turns during gaps

This test starts **after detection**. A track moves away from its initial coordinate and doubles back. Only the endpoints have direct detections. Noisy candidates provide weak evidence inside the gap. The test draws 24 examples at each gap length of 20, 30, 40 and 50 frames. Speeds range from 30 to 55 units per frame. The noise has a standard deviation of 45 units per axis and each candidate has a 10% chance of losing its signal. The seed is 420.

Only the 3,360 hidden samples count. A missing estimate is a failure. The initial engine interpolates between the endpoints. Later versions may use the weak candidates to follow the turn.

### Overlapping opponents

This test checks **implementation agreement**. It forces ten queries, five per team, onto a single candidate cell in each of 32 generated inputs. Using the packaged checkpoint, it compares reuse of a shared image crop against scoring each query separately. A query passes if identity similarity, identity margin and fused score all agree within absolute and relative tolerances of 10⁻⁵. There are 320 queries. Actual player identification in match footage requires a separate evaluation.

### Replay boundaries

This test checks **clip construction**. Twelve known cuts of one or two frames interrupt a 200-frame sequence. Each frame encodes its index as a pixel intensity. A recorder takes the place of the detector so the test can inspect the exact images sent to it.

Each of the 72 live centers within three frames of a cut must use the correct neighbors. If reaching a neighbor would cross a cut, the center image must replace that neighbor. This test assumes the cut is already known. It does not measure replay discovery.

## Adding a version

1. Pin the full public commit ID in [history.py](history.py). Confirm that the comparison group uses the same checkpoint digest. Start a separate group when the weights change.
2. Rerun the full history on identical inputs. Allow about 20 minutes on a single laptop CPU thread. Preserve regressions and ties. Keep a separate series if the fixture or scoring rule changes.
3. Review the counts and environment, then replace [results.json](results.json) with the reviewed output. Run `python benchmarks/cards.py` and check the chart ranges, alt text and summary in the main README.
4. Keep the actual game evaluation separate. Synthetic images cannot establish performance on another league, broadcast layout or teamfight.
