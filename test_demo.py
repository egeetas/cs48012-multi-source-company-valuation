import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from comparison import compare
from demo import main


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

    def test_apple_two_metrics_and_non_calendar_periods(self):
        for metric, amounts, expected in (
            ("net_sales", (383285, 391035), 2.02),
            ("operating_income", (114301, 123216), 7.80),
        ):
            with self.subTest(metric=metric):
                old, new, filing, _, change = compare(
                    self.data, "Apple", metric, 2023, 2024, "consolidated"
                )
                self.assertEqual((old["value"], new["value"]), amounts)
                self.assertEqual((old["end"], new["end"]), ("2023-09-30", "2024-09-28"))
                self.assertEqual(filing["accession"], "0000320193-24-000123")
                self.assertAlmostEqual(change, expected, places=2)

    def test_reject_mismatched_units(self):
        self.data["records"][2]["unit"] = "USD thousands"
        with self.assertRaisesRegex(ValueError, "units or issuer"):
            self.compare()

    def test_reject_nonconsecutive_periods(self):
        self.data["records"][2]["start"] = "2024-01-02"
        with self.assertRaisesRegex(ValueError, "consecutive full fiscal years"):
            self.compare()

    def test_reject_ambiguous_pairs(self):
        self.data["records"].append(dict(self.data["records"][1]))
        with self.assertRaisesRegex(ValueError, "multiple supported pairs"):
            self.compare()

    def test_json_warning_has_no_percentage(self):
        output = io.StringIO()
        with redirect_stdout(output):
            status = main(["--metric", "missing", "--json"])
        (result,) = json.loads(output.getvalue())["results"]
        self.assertEqual(status, 1)
        self.assertEqual(result["status"], "warning")
        self.assertNotIn("change_percent", result)


if __name__ == "__main__":
    unittest.main()
