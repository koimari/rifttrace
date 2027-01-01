# Contributing to RiftTrace

A useful first contribution is a small failure case. Examples include a flipped minimap, two icons changing places and a clock jump during a replay.

## Local checks

Use a Python 3.12 environment and install FFmpeg. From the repository root run

```sh
python -m pip install -e . ruff==0.17.8
ruff check rifttrace tests benchmarks
python -m unittest discover -s tests -v
python -m rifttrace --help
```

The tests run on CPU with the shipped checkpoint. They use generated tensors and temporary files. No downloads or match data are needed after installation.

For changes to inference, [run the synthetic benchmarks](benchmarks/README.md#reproduce-the-results). The unit tests check that the README charts match the saved counts. They do not rerun historical engines.

## Changes to tracking

1. Describe the failure and add a deterministic test.
2. Compare the baseline and proposed change on identical frames. Include missing samples, location error, identity mistakes and runtime. State whether any game was used during tuning.
3. Keep estimated rows distinguishable from detections. Update the model card when output semantics or thresholds change.
4. Keep recordings, account data and private telemetry out of issues, logs and commits. Use synthetic examples or a minimal reproduction you have permission to share.

When reporting a bug, include the command, OS, Python and PyTorch versions, video resolution, minimap placement, expected behavior and observed behavior. Remove personal paths first.
