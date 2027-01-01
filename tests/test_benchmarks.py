"""Keep published charts tied to measured results without running the historical engines."""

import hashlib
import json
import unittest
from pathlib import Path
from xml.etree import ElementTree

from benchmarks import cards


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.results = json.loads((cards.HERE / "results.json").read_text(encoding="utf-8"))

    def test_same_checkpoint_and_cases(self):
        weights = Path(__file__).resolve().parents[1] / "rifttrace" / "rifttrace.pt"
        digest = hashlib.sha256(weights.read_bytes()).hexdigest()
        self.assertEqual(list(self.results), list(cards.REVISIONS))
        for row in self.results.values():
            self.assertEqual(row["checkpoint"], digest)
            self.assertEqual(len(row["crossings"]), 4)
            for clip in row["crossings"]:
                self.assertEqual(clip["eligible"], 1200)
                self.assertEqual(clip["middle_eligible"], 300)
                self.assertLessEqual(clip["middle_correct"], clip["middle_eligible"])
                self.assertLessEqual(clip["correct"], clip["returned"])
                self.assertLessEqual(clip["returned"], clip["eligible"])
                self.assertGreaterEqual(clip["return_loss_sum"], 0)

    def test_cards_match_measured_counts(self):
        readme = (cards.HERE.parent / "README.md").read_text(encoding="utf-8")
        for key in cards.CARDS:
            with self.subTest(card=key):
                image = cards.HERE / f"{key}.svg"
                self.assertIn(f"benchmarks/{image.name}", readme)
                svg = image.read_text(encoding="utf-8")
                self.assertEqual(svg, cards.card(self.results, key))
                labels = list(ElementTree.fromstring(svg).itertext())
                for sha in cards.REVISIONS:
                    self.assertIn(sha[:7], labels)

    def test_incomparable_runs_are_rejected(self):
        self.results[cards.REVISIONS[0]]["cuts"]["eligible"] += 1
        with self.assertRaisesRegex(ValueError, "denominators"):
            cards.card(self.results, "cuts")
