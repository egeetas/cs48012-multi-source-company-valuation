"""Run an offline, evidence-backed net-sales comparison."""
import json
from itertools import product
from pathlib import Path


def compare(data, company, metric, earlier_year, later_year, scope):
    """Return one evidenced pair, or raise instead of mixing reporting scopes."""
    filings = {item["id"]: item for item in data["filings"]}
    candidates = [
        row for row in data["records"]
        if row["company"] == company and row["metric"] == metric
        and row["scope"] == scope and row["unit"]
        and row["start"] == f'{row["year"]}-01-01'
        and row["end"] == f'{row["year"]}-12-31'
    ]
    earlier = [row for row in candidates if row["year"] == earlier_year]
    later = [row for row in candidates if row["year"] == later_year]
    matches = []
    for old, new in product(earlier, later):
        filing = filings.get(new["filing_id"])
        if (
            filing is None or filing["report_year"] != later_year
            or old["filing_id"] != new["filing_id"]
            or old["unit"] != new["unit"] or old["cik"] != new["cik"]
        ):
            continue
        evidence = [
            note for note in data["evidence"]
            if note["filing_id"] == filing["id"]
            and {old["id"], new["id"]} <= set(note["record_ids"])
        ]
        if not any(note["kind"] == "scope" and note["scope"] == scope
                   for note in evidence):
            continue
        if not any(note["kind"] == "amounts" for note in evidence):
            continue
        matches.append((old, new, filing, evidence))

    if len(matches) != 1:
        raise ValueError("No unique comparable annual pair with scope and amount evidence.")
    old, new, filing, evidence = matches[0]
    if old["value"] == 0:
        raise ValueError("The earlier net-sales amount is zero.")
    change = (new["value"] - old["value"]) / old["value"] * 100
    return old, new, filing, evidence, change


def main():
    data = json.loads(Path(__file__).with_name("fixture.json").read_text(encoding="utf-8"))
    print("How did 3M's continuing-operations net sales change from 2023 to 2024?")
    print("Data: offline fixture prepared from official filings.")
    try:
        old, new, filing, evidence, change = compare(
            data, "3M", "net_sales", 2023, 2024, "continuing_operations"
        )
    except ValueError as error:
        print(f"Rule-based control — Warning: {error}")
    else:
        print("Rule-based control — same filing, unit and scope")
        for row in (old, new):
            print(f'  FY{row["year"]}: {row["value"]:,} {row["unit"]} '
                  f'({row["scope"].replace("_", " ")})')
        print(f'  Source for both amounts: FY{filing["report_year"]} Form 10-K, '
              f'{filing["section"]}')
        print(f'  {filing["url"]}')
        for note in evidence:
            print(f'  {note["section"]} (summary): {note["summary"]}')
        print(f"  Year-over-year change: {change:+.2f}% (not organic growth)")
    print("Adaptive agent — not run; proposed only. No values or evidence selected.")


if __name__ == "__main__":
    main()
