"""Evaluate generated tracks against independently ordered sparse reference rows."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from rifttrace.__main__ import export, roster
from rifttrace.evaluate import evaluate, main


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.path = root / "tracks.parquet"
        self.csv = root / "reference.csv"
        players = roster(Path("examples/roster.json"), root)
        self.header = "video_ms,team,champion,alive,x,z,in_fight"
        self.rows = [
            f"1000,{'blue' if i < 5 else 'red'},{p['champion']},1,{i * 1000},500,{int(i < 3)}"
            for i, p in enumerate(players)
        ]
        xy = np.zeros((2, 10, 2))
        xy[:, :, 0] = np.arange(10) * 1000
        xy[:, :, 1] = 500
        xy[0, 0] = [450, 500]
        xy[0, 1] = [8000, 500]
        xy[0, 2] = np.nan
        kinds = np.ones((2, 10), np.uint8)
        kinds[0, :4] = [2, 3, 0, 1]
        export(self.path, players, 1, 3, [0, 2], xy, kinds, np.ones_like(kinds, float), 1)
        table = pq.read_table(self.path)
        self.table = table.take(list(range(29, -1, -1)))

    def run_rows(self, rows, header=None):
        self.csv.write_text("\n".join([header or self.header, *rows]), encoding="utf-8-sig")
        return evaluate(self.table, self.csv)

    def test_450_boundary_identity_order_and_annotated_fight(self):
        r = self.run_rows(self.rows[::-1])
        self.assertEqual((r["all"]["eligible"], r["all"]["correct"]), (10, 8))
        self.assertEqual(r["all"]["returned"], 9)
        self.assertAlmostEqual(r["all"]["confidence"]["accuracy"], 8 / 9)
        self.assertEqual(r["fight"]["eligible"], 3)
        self.assertEqual(r["fight"]["correct"], 1)
        self.assertEqual(r["fight"]["error_proximity"]["opponent_only"], 1)
        self.assertEqual(r["fight"]["groups"]["all_correct"], 0)
        self.assertEqual(r["all"]["by_source"]["interpolated"], {"count": 1, "correct": 1})
        self.assertEqual(r["all"]["by_source"]["held"], {"count": 1, "correct": 0})

    def test_outside_window_and_cuts_are_misses(self):
        rows = [row.replace("1000,", f"{t},", 1) for t in (900, 1100, 1300) for row in self.rows]
        r = self.run_rows(rows)
        self.assertEqual(r["all"]["eligible"], 30)
        self.assertEqual(r["all"]["returned"], 0)
        self.assertEqual(r["all"]["by_source"]["outside"]["count"], 20)
        self.assertEqual(r["all"]["by_source"]["unavailable"]["count"], 10)
        self.assertIsNone(r["all"]["confidence"]["brier"])
        self.assertIsNone(r["all"]["swap_rate"])
        json.dumps(r, allow_nan=False)

    def test_dead_and_optional_fight_column(self):
        rows = [row.rsplit(",", 1)[0] for row in self.rows]
        rows[8] = "1000,red,Ezreal,0,,"
        r = self.run_rows(rows, self.header.rsplit(",", 1)[0])
        self.assertEqual(r["all"]["eligible"], 9)
        self.assertEqual(r["all"]["swap_rate"], 0)
        self.assertIsNone(r["fight"])
        self.assertEqual(r["clusters"]["eligible"], 9)

    def test_invalid_rows_fail_closed(self):
        for bad in [
            "1000,red,Ornn,1,0,500,1",
            "1000,blue,Ornn,0,,,1",
            "1000,blue,Ornn,1,nan,500,1",
            "1000,blue,Ornn,1,0,500,yes",
            "1000,blue,Ornn,2,0,500,0",
            "1000,blue,Ornn,1,0,500",
            "1000,blue,Ornn,1,0,500,0,extra",
            "1000.5,blue,Ornn,1,0,500,0",
            "-1,blue,Ornn,1,0,500,0",
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.run_rows([bad, *self.rows[1:]])
        for rows in ([], self.rows[:-1], self.rows + self.rows, self.rows[1:] + self.rows[1:2]):
            with self.assertRaises(ValueError):
                self.run_rows(rows)
        with self.assertRaises(ValueError):
            self.run_rows(self.rows, self.header.replace("alive", "champion"))

    def test_no_rounding_or_nearest_time(self):
        with self.assertRaisesRegex(ValueError, "grid"):
            self.run_rows([row.replace("1000,", "1050,", 1) for row in self.rows])

    def test_sample_file_uses_the_example_roster(self):
        result = evaluate(self.table, "examples/reference.csv")
        self.assertEqual(result["reference_ticks"], 1)
        self.assertEqual(result["all"]["eligible"], 9)
        self.assertEqual(result["fight"]["eligible"], 6)
        self.assertEqual(result["clusters"]["eligible"], 6)

    def test_sparse_rows_keep_sample_times_and_empty_groups(self):
        rows = [
            f"{t},{team},{champion},{alive},{x},{z},0"
            for t in (1000, 1200)
            for _, team, champion, alive, x, z, _ in (row.split(",") for row in self.rows)
        ]
        report = self.run_rows(rows)
        self.assertEqual(report["all"]["eligible"], 20)
        self.assertEqual(report["all"]["correct"], 18)
        self.assertEqual(report["all"]["groups"]["all_correct"], 1)
        self.assertIsNone(report["fight"])
        with self.assertRaises(ValueError):
            evaluate(self.table.slice(1), self.csv)

    def test_no_live_references(self):
        with self.assertRaisesRegex(ValueError, "living"):
            self.run_rows([",".join(row.split(",")[:3] + ["0", "", "", "0"]) for row in self.rows])

    def test_command(self):
        expected = self.run_rows(self.rows)
        args = [str(self.path), str(self.csv)]
        with contextlib.redirect_stdout(io.StringIO()) as s:
            main([*args, "--json"])
        self.assertEqual(json.loads(s.getvalue()), expected)
        with contextlib.redirect_stdout(io.StringIO()) as s:
            main(args)
        self.assertIn("8/10", s.getvalue())
        self.assertIn("1/3", s.getvalue())
