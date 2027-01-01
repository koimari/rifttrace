"""Exercise the public report on real exports built from synthetic tracks."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from rifttrace.__main__ import export, roster
from rifttrace.summary import main, summarize


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.path = root / "test.parquet"
        players = roster(Path("examples/roster.json"), root)
        xy = np.ones((4, 10, 2))
        kinds = np.ones((4, 10), dtype=np.uint8)
        kinds[:, 0] = [0, 0, 2, 3]
        kinds[:, 1] = 0
        xy[kinds == 0] = np.nan
        export(self.path, players, 23.5, 5, [0, 1, 3, 4], xy, kinds, np.ones_like(kinds, float), 1)
        self.table = pq.read_table(self.path)

    def test_missing_and_unavailable_remain_separate(self):
        result = summarize(self.table)
        self.assertEqual(result["samples"], 5)
        self.assertEqual(result["unavailable_samples"], 1)
        self.assertEqual(result["hz"], 10)
        players = {p["champion"]: p for p in result["players"]}
        player = players["Ornn"]
        self.assertEqual(player["returned"], 2)
        self.assertEqual(player["interpolated"], 1)
        self.assertEqual(player["held"], 1)
        self.assertEqual(player["detected"], 0)
        self.assertEqual(player["missing"], 2)
        self.assertAlmostEqual(player["mean_confidence"], (0.98 + 0.60) / 2)
        self.assertEqual(player["longest_missing"], dict(first_ms=23500, last_ms=23600, samples=2))
        self.assertIsNone(players["Vi"]["mean_confidence"])
        self.assertEqual(players["Vi"]["longest_missing"]["samples"], 2)
        self.assertIsNone(players["Orianna"]["longest_missing"])

    def test_rates_and_order(self):
        table = self.table.slice(0, 20)
        shuffled = table.take(list(reversed(range(len(table)))))
        self.assertEqual(summarize(shuffled), summarize(table))
        timestamps = [50] * 10 + [550] * 10
        slower = table.set_column(0, "video_ms", [timestamps])
        self.assertEqual(summarize(slower)["hz"], 2)
        self.assertIsNone(summarize(table.slice(0, 10))["hz"])

    def test_reject_missing_rows_duplicates_and_gaps_in_timestamps(self):
        for table in [
            self.table.slice(1),
            self.table.drop(["source"]),
            self.table.take([0] + list(range(0, 49))),
            pa.concat_tables([self.table.slice(0, 10), self.table.slice(20)]),
        ]:
            with self.assertRaises(ValueError):
                summarize(table)

    def test_reject_inconsistent_rows(self):
        for name, value in [
            ("source", "lost"),
            ("source", "unavailable"),
            ("confidence", 2.0),
            ("confidence", float("nan")),
            ("x", 30.0),
            ("team", "red"),
        ]:
            array = self.table[name].to_pylist()
            array[0] = value
            table = self.table.set_column(self.table.schema.get_field_index(name), name, [array])
            with self.subTest(name=name), self.assertRaises(ValueError):
                summarize(table)

    def test_all_unavailable_has_no_player_gaps(self):
        report = summarize(self.table.slice(20, 10))
        self.assertEqual(report["unavailable_samples"], 1)
        self.assertEqual(report["longest_unavailable"]["first_ms"], 23700)
        for player in report["players"]:
            self.assertEqual(player["missing"], 0)
            self.assertEqual(player["returned"], 0)
            self.assertIsNone(player["longest_missing"])
            self.assertIsNone(player["mean_confidence"])

    def test_json_and_text(self):
        def run(*options):
            out = StringIO()
            with patch("sys.argv", ["summary", str(self.path), *options]), redirect_stdout(out):
                main()
            return out.getvalue()

        self.assertEqual(json.loads(run("--json")), summarize(self.table))
        self.assertIn("Unavailable", run())
        self.assertIn("23.500", run())
