"""Evaluate generated tracks against independently ordered sparse reference rows."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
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

    def test_reference_support_keeps_sparse_endpoints_and_requires_each_step(self):
        # Reference extends beyond the export. One fighter is dead at 2s, all lack 5s.
        rows = []
        for t in (6, 1, 4, 2, 3):
            for i, row in enumerate(self.rows):
                fields = row.split(",")
                fields[0] = str(t * 1000)
                if t == 2 and i == 0:
                    fields[3:] = ["0", "", "", "0"]
                rows.append(",".join(fields))
        support = self.run_rows(rows)["reference_support"]
        self.assertEqual(list(support), ["1s", "2s", "3s", "5s", "10s"])
        self.assertEqual(support["1s"]["paths"], 28)
        self.assertEqual(support["2s"]["endpoints"], 29)
        self.assertEqual(support["2s"]["paths"], 18)
        self.assertEqual(support["2s"]["fight_start_paths"], 4)
        self.assertEqual(support["5s"], dict(
            time_pairs=1, endpoints=10, paths=0, fight_start_endpoints=3, fight_start_paths=0
        ))
        self.assertFalse(any(support["10s"].values()))

    def test_reference_support_uses_exact_offsets_and_start_fight_flags(self):
        rows = []
        for t in (4000, 4500, 5000, 6000, 14001, 2**63 - 1):
            for row in self.rows:
                fields = row.split(",")
                fields[0] = str(t)
                if t != 4000:
                    fields[-1] = "0"
                rows.append(",".join(fields))
        support = self.run_rows(rows)["reference_support"]
        self.assertEqual(support["2s"]["fight_start_paths"], 3)
        self.assertEqual(support["2s"]["paths"], 10)
        self.assertEqual(support["10s"]["time_pairs"], 0)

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

    def test_estimate_confidence_is_separate_from_detections(self):
        report = self.run_rows(self.rows[::-1])
        values = report["all"]["confidence_by_source"]
        self.assertEqual(set(values), {"detected", "interpolated", "held"})
        self.assertEqual(values["detected"]["returned"], 7)
        self.assertEqual(values["detected"]["accuracy"], 1)
        self.assertEqual(values["interpolated"]["accuracy"], 1)
        self.assertEqual(values["held"]["accuracy"], 0)
        self.assertAlmostEqual(values["held"]["mean"], 0.6)
        self.assertAlmostEqual(values["held"]["log_loss"], -np.log1p(-float(np.float32(0.6))))
        self.assertAlmostEqual(values["held"]["ece"], 0.6)
        self.assertIsNone(report["fight"]["confidence_by_source"]["detected"])
        weighted = sum(item["log_loss"] * item["returned"] for item in values.values())
        self.assertAlmostEqual(weighted / 9, report["all"]["confidence"]["log_loss"])

    def test_only_a_scored_counterpart_can_confirm_a_duplicate(self):
        report = self.run_rows(self.rows)
        # The held position follows red slot 3, outside the three annotated fighters.
        self.assertEqual(report["all"]["nearby_errors"]["duplicate"], 1)
        self.assertEqual(report["fight"]["nearby_errors"]["unresolved"], 1)
        self.assertEqual(report["fight"]["nearby_errors"]["duplicate"], 0)
        self.assertEqual(report["fight"]["swap_rate"], 0.5)

    def test_outside_window_and_cuts_are_misses(self):
        rows = [row.replace("1000,", f"{t},", 1) for t in (900, 1100, 1300) for row in self.rows]
        r = self.run_rows(rows)
        self.assertEqual(r["all"]["eligible"], 30)
        self.assertEqual(r["all"]["returned"], 0)
        self.assertEqual(r["all"]["by_source"]["outside"]["count"], 20)
        self.assertEqual(r["all"]["by_source"]["unavailable"]["count"], 10)
        self.assertIsNone(r["all"]["confidence"]["brier"])
        self.assertIsNone(r["all"]["confidence"]["log_loss"])
        self.assertIsNone(r["all"]["swap_rate"])
        self.assertTrue(all(v is None for v in r["all"]["confidence_by_source"].values()))
        self.assertEqual(sum(r["all"]["nearby_errors"].values()), 0)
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

    def test_paired_changes_and_reversed_input_order(self):
        plain = self.run_rows(self.rows[::-1])
        self.assertNotIn("paired", plain["all"])
        baseline = pq.read_table(self.path)
        # Fix the misplaced fighter in the baseline but lose a different player.
        x = baseline["x"].to_pylist()
        x[1], x[6] = 1000, 100
        baseline = baseline.set_column(baseline.column_names.index("x"), "x", pa.array(x))
        result = evaluate(self.table, self.csv, baseline=baseline)
        pair = result["all"]["paired"]
        self.assertEqual((pair["baseline_correct"], pair["candidate_correct"]), (8, 8))
        self.assertEqual((pair["gained"], pair["lost"]), (1, 1))
        self.assertEqual(pair["transitions"]["missing"]["missing"], 1)
        self.assertEqual(pair["coverage_change"], 0)
        fight = result["fight"]["paired"]
        self.assertEqual((fight["gained"], fight["lost"]), (0, 1))
        self.assertEqual(fight["coverage_change"], -1 / 3)
        self.assertEqual(result["clusters"]["paired"], pair)

    def test_paired_windows_keep_outside_and_unavailable_rows(self):
        self.run_rows([row.replace("1000,", f"{t},", 1)
                       for t in (1000, 1100, 1200) for row in self.rows])
        rows = pq.read_table(self.path)
        result = evaluate(rows.slice(10), self.csv, baseline=rows.slice(0, 20))
        pair = result["all"]["paired"]
        self.assertEqual(pair["eligible"], 30)
        self.assertEqual((pair["gained"], pair["lost"]), (10, 8))
        self.assertEqual(pair["transitions"]["missing"]["missing"], 11)
        self.assertEqual(pair["transitions"]["misplaced"]["missing"], 1)

    def test_paired_baseline_validation(self):
        self.run_rows(self.rows)
        table = self.table
        other = pa.array(["New" if s == "Ornn" else s for s in table["champion"].to_pylist()])
        with self.assertRaisesRegex(ValueError, "roster"):
            evaluate(table, self.csv, baseline=table.set_column(
                table.column_names.index("champion"), "champion", other
            ))
        with self.assertRaises(ValueError):
            evaluate(table, self.csv, baseline=table.slice(1))
        stamps = pa.array(table["video_ms"].to_numpy() - 50)
        with self.assertRaisesRegex(ValueError, "grid"):
            evaluate(table, self.csv, baseline=table.set_column(
                table.column_names.index("video_ms"), "video_ms", stamps
            ))

    def test_shared_confidence_uses_each_runs_own_outcome(self):
        self.run_rows(self.rows)
        before = pq.read_table(self.path)
        # Restrict the candidate to the later frame. No shared returns at 1000.
        report = evaluate(before.slice(20), self.csv, baseline=before)
        shared = report["all"]["paired"]["shared_confidence"]
        self.assertEqual(shared, dict(count=0, baseline_log_loss=None, candidate_log_loss=None))

        # One candidate return, wrong with 75% confidence. Baseline was correct.
        rows = before.to_pylist()
        for i, row in enumerate(rows[:10]):
            if i == 0:
                row.update(x=900, confidence=0.75)
            else:
                row.update(x=None, z=None, source="missing", confidence=0)
        after = pa.Table.from_pylist(rows, schema=before.schema)
        report = evaluate(after, self.csv, baseline=before)
        shared = report["fight"]["paired"]["shared_confidence"]
        self.assertEqual(shared["count"], 1)
        self.assertAlmostEqual(shared["baseline_log_loss"], -np.log(before["confidence"][0].as_py()))
        self.assertAlmostEqual(shared["candidate_log_loss"], -np.log(0.25))
        self.assertEqual(report["all"]["eligible"], 10)
        self.assertEqual(report["all"]["returned"], 1)

    def test_paired_command(self):
        self.run_rows(self.rows)
        args = [str(self.path), str(self.csv), "--baseline", str(self.path)]
        with contextlib.redirect_stdout(io.StringIO()) as s:
            main([*args, "--json"])
        self.assertEqual(json.loads(s.getvalue())["fight"]["paired"]["baseline_correct"], 1)
        with contextlib.redirect_stdout(io.StringIO()) as s:
            main(args)
        self.assertIn("Baseline 8/10", s.getvalue())
        self.assertIn("Gained 0   Lost 0", s.getvalue())
        self.assertIn("Shared returns 9", s.getvalue())
        self.assertIn("Log loss", s.getvalue())

    def test_intervals_use_video_time_and_keep_outside_misses(self):
        # Two earlier annotations share a block. Only the later one is in the
        # candidate window. A single fight cannot supply an interval.
        rows = [
            f"{t},{team},{champion},{alive},{x},{z},{fight if t == 1000 else 0}"
            for t in (50, 900, 1000)
            for _, team, champion, alive, x, z, fight in (row.split(",") for row in self.rows)
        ]
        self.run_rows(rows[::-1])
        baseline = pq.read_table(self.path).slice(20)
        plain = evaluate(self.table, self.csv, baseline=baseline)
        report = evaluate(self.table, self.csv, baseline=baseline, block_seconds=1)
        for key in ("all", "clusters", "fight"):
            pair = report[key]["paired"]
            interval = pair.pop("interval")
            self.assertEqual(interval["block_seconds"], 1)
            self.assertEqual(interval["blocks"], 2)
            loss = interval["shared_log_loss"]
            self.assertEqual(loss["shared"], 0)
            self.assertIsNone(loss["log_loss_change"])
            self.assertEqual(interval["coverage_change"], pair["coverage_change"])
            if key == "fight":
                self.assertEqual(interval["contributing_blocks"], 1)
                self.assertIsNone(interval["lower"])
                self.assertIsNone(interval["upper"])
            else:
                self.assertEqual(pair["eligible"], 30)
                self.assertEqual(interval["valid_draws"], 5000)
                self.assertEqual((interval["lower"], interval["upper"]), (0, 0.8))
        self.assertEqual(report, plain)

    def test_interval_requires_baseline_and_positive_integer_duration(self):
        self.run_rows(self.rows)
        with self.assertRaisesRegex(ValueError, "baseline"):
            evaluate(self.table, self.csv, block_seconds=60)
        for bad in (0, -1, 0.5, True, "1"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "positive integer"):
                evaluate(self.table, self.csv, baseline=self.table, block_seconds=bad)

    def test_interval_command_formats_changes_in_percentage_points(self):
        self.run_rows([row.replace("1000,", f"{t},", 1)
                       for t in (900, 1000) for row in self.rows])
        args = [str(self.path), str(self.csv), "--block-seconds", "1"]
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            main(args)
        self.assertIn("baseline", err.getvalue())
        args += ["--baseline", str(self.path)]
        with contextlib.redirect_stdout(io.StringIO()) as s:
            main([*args, "--json"])
        self.assertEqual(json.loads(s.getvalue())["all"]["paired"]["interval"]["lower"], 0)
        with contextlib.redirect_stdout(io.StringIO()) as s:
            main(args)
        self.assertIn("95% block interval +0.00 to +0.00 percentage points", s.getvalue())
        self.assertIn("Log loss change +0.0000 nats", s.getvalue())
        # The reference at 900 ms precedes both exports. Only the second
        # block contributes a shared confidence observation.
        self.assertIn("Log loss change +0.0000 nats   95% block interval unavailable", s.getvalue())
        self.assertIn("Contributing blocks 1/2", s.getvalue())
        self.assertIn("Contributing blocks 2/2", s.getvalue())
        with contextlib.redirect_stdout(io.StringIO()) as s:
            main([*args, "--block-seconds", "60"])
        self.assertIn("95% block interval unavailable", s.getvalue())
        self.assertIn("Contributing blocks 1/1", s.getvalue())

    def test_shared_loss_interval_spans_two_returning_blocks(self):
        rows = self.table.to_pylist()
        for row in rows:
            row["video_ms"] -= 100
        pq.write_table(pa.Table.from_pylist(rows, schema=self.table.schema), self.path)
        self.run_rows([row.replace("1000,", f"{t},", 1)
                       for t in (900, 1100) for row in self.rows])
        args = [str(self.path), str(self.csv), "--baseline", str(self.path), "--block-seconds", "1"]
        with contextlib.redirect_stdout(io.StringIO()) as s:
            main(args)
        self.assertIn("95% block interval +0.0000 to +0.0000 nats", s.getvalue())
        self.assertIn("Contributing blocks 2/2", s.getvalue())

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
