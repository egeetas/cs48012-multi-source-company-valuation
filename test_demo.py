import json
import unittest
from pathlib import Path

from demo import compare


class RuleBasedComparisonTest(unittest.TestCase):
    def setUp(self):
        self.data = json.loads(
            Path(__file__).with_name("fixture.json").read_text(encoding="utf-8")
        )

    def compare(self):
        return compare(self.data, "3M", "net_sales", 2023, 2024, "continuing_operations")

    def test_comparable_pair_and_sources(self):
        old, new, filing, evidence, change = self.compare()
        self.assertEqual((old["value"], new["value"]), (24610, 24575))
        self.assertAlmostEqual(change, -0.14, places=2)
        self.assertTrue(filing["url"].endswith("/000006674025000006/mmm-20241231.htm"))
        self.assertEqual({note["id"] for note in evidence}, {"scope_note", "revenue_note"})

    def test_missing_comparable_record(self):
        self.data["records"] = [
            row for row in self.data["records"] if row["id"] != "comparative_2023"
        ]
        with self.assertRaisesRegex(ValueError, "No unique comparable"):
            self.compare()

    def test_missing_scope_evidence(self):
        self.data["evidence"] = [
            note for note in self.data["evidence"] if note["kind"] != "scope"
        ]
        with self.assertRaisesRegex(ValueError, "No unique comparable"):
            self.compare()


if __name__ == "__main__":
    unittest.main()
