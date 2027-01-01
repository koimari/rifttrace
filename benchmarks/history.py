"""Run the same benchmark on pinned commits from a full, local Git clone."""

import io
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REVISIONS = (
    "fb5e43dce5f0bea9e806ba02276f9fc85fb4e5dd",
    "047afaba1beb9fb7219f9c7e90e5ddb47a15aae6",
    "03a288bc50a2bc4d00527cdb7369c739db2554b9",
    "c1e628276e2976747136adb0b37a8dec7b3ce792",
    "791676c7d1a4d44e1670198c6c376280533978fa",
    "ccbf5b000fe697bb5319e3ca26de8a3bf554e708",
)


def measure(commit):
    archive = subprocess.check_output(
        ["git", "archive", "--format=zip", commit, "rifttrace"], cwd=HERE.parent
    )
    with tempfile.TemporaryDirectory() as tree:
        with zipfile.ZipFile(io.BytesIO(archive)) as source:
            source.extractall(tree)
        # Separate processes avoid reusing the previous revision's imported code.
        raw = subprocess.check_output([sys.executable, str(HERE / "run.py")], cwd=tree)
        return json.loads(raw)


def main():
    rows = {}
    for commit in REVISIONS:
        print(f"Benchmarking {commit[:7]}", file=sys.stderr, flush=True)
        rows[commit] = measure(commit)
    if len({row["checkpoint"] for row in rows.values()}) != 1:
        raise ValueError("Checkpoint changed. Start a new comparison group.")
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
