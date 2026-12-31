"""Explicitly fetch the ten roster portraits and a map reference from Data Dragon."""

import argparse
import re
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from .__main__ import roster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roster", type=Path)
    parser.add_argument("--version", help="Data Dragon version, e.g. 15.1.1")
    parser.add_argument("--dir", type=Path, default=Path("assets"))
    args = parser.parse_args()
    players = roster(args.roster, args.dir)
    host = "https://ddragon.leagueoflegends.com"
    version = args.version
    if not version:
        import json

        with urlopen(host + "/api/versions.json", timeout=20) as response:
            version = json.load(response)[0]
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        parser.error("Expected a Data Dragon version with three numbers")
    assets = [("champion", p["icon"]) for p in players] + [("map", args.dir / "map11.png")]
    args.dir.mkdir(parents=True, exist_ok=True)
    for folder, dest in assets:
        if dest.exists():
            print("Keeping", dest)
            continue
        url = f"{host}/cdn/{version}/img/{folder}/{dest.name}"
        with urlopen(url, timeout=25) as response:
            data = response.read(8_000_000)
        if (
            not data.startswith(b"\x89PNG\r\n\x1a\n")
            or cv2.imdecode(np.frombuffer(data, np.uint8), 1) is None
        ):
            raise ValueError(f"Invalid image at {url}")
        with dest.open("xb") as f:
            f.write(data)
        print(version, dest)


if __name__ == "__main__":
    main()
