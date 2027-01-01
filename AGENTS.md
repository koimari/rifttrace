# Working on RiftTrace

Start with README.md, docs/model.md and CONTRIBUTING.md. Use the smallest test that demonstrates the change.

| Task | Entry point |
| --- | --- |
| CLI, roster, schema | rifttrace/__main__.py |
| Export summaries and gap review | rifttrace/summary.py, tests/test_summary.py |
| Crop, time axis, cuts | rifttrace/auto_roi.py, fast_decode.py, replay_gate.py |
| Replay scans and review images | rifttrace/replays.py, review.py, tests/test_replays.py, tests/test_review.py |
| Network and inference | rifttrace/model.py, backbone.py, engine.py |
| Identity and estimates | rifttrace/tracking.py, recovery.py, refinement.py |
| Scoring and reference CSV alignment | rifttrace/metrics.py, rifttrace/evaluate.py, tests/test_evaluate.py |
| README benchmark cards and pinned engine comparisons | benchmarks/README.md, benchmarks/run.py, tests/test_benchmarks.py |

- Run `python -m unittest discover -s tests -v` and `ruff check rifttrace tests benchmarks`. Add a regression test for a corrected failure.
- Keep inference independent of reference labels, match IDs and network services. The asset downloader is an explicit separate command.
- Keep missing rows in scoring. Preserve the coordinate convention, timestamps, source field and unknown positions. Compare on the same sample mask.
- Test recovery modes on the same inputs. Refinement may update only interpolated coordinates. Include a cut and a competing icon in regression tests.
- Record whether results are exploratory or independent. A forecast at time t must be unchanged when all later frames are replaced. Test this explicitly.
- Do not publish private recordings, reference data, local paths or unreviewed weights. When changing the checkpoint, verify strict loading, provenance and the digest in docs/model.md.
