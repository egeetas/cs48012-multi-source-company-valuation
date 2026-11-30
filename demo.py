"""Command-line interface for the offline financial-input comparison."""
import argparse
import json
from pathlib import Path

from comparison import ComparisonError, compare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--company", default="3M")
    parser.add_argument("--metric", action="append", help="Repeat to compare multiple metrics.")
    parser.add_argument("--scope", default="continuing_operations")
    parser.add_argument("--from-year", type=int, default=2023)
    parser.add_argument("--to-year", type=int, default=2024)
    parser.add_argument("--json", action="store_true", help="Emit a structured report.")
    args = parser.parse_args(argv)
    data = json.loads(Path(__file__).with_name("fixture.json").read_text(encoding="utf-8"))
    report = {
        "company": args.company,
        "input": "offline fixture prepared from official filings",
        "agent_status": "not run; proposed only",
        "results": [],
    }
    for metric in args.metric or ["net_sales"]:
        row = {"metric": metric, "scope": args.scope, "years": [args.from_year, args.to_year]}
        try:
            old, new, filing, evidence, change = compare(
                data, args.company, metric, args.from_year, args.to_year, args.scope
            )
        except ComparisonError as error:
            row.update(status="warning", warning=str(error))
        else:
            row.update(status="compared", records=[old, new], filing=filing,
                       evidence=evidence, change_percent=change)
        report["results"].append(row)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(f'{args.company} | Rule-based control | {report["input"]}')
        for row in report["results"]:
            print(f'\n{row["metric"].replace("_", " ").title()} — {args.scope.replace("_", " ")}')
            if row["status"] == "warning":
                print(f'  Warning: {row["warning"]}')
                continue
            for record in row["records"]:
                print(f'  FY{record["year"]}: {record["value"]:,} {record["unit"]} '
                      f'({record["start"]} to {record["end"]})')
            print(f'  Source: {row["filing"]["section"]} — {row["filing"]["url"]}')
            for note in row["evidence"]:
                print(f'  {note["section"]} (summary): {note["summary"]}')
            print(f'  Year-over-year change: {row["change_percent"]:+.2f}% (not organic growth)')
        print(f'\nAdaptive agent — {report["agent_status"]}.')
    return 1 if any(row["status"] == "warning" for row in report["results"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
