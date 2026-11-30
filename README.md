# Multi-Source Company Valuation Agent — Group 13

Phase A tests one question before any valuation: how did 3M's continuing-operations net sales change from FY2023 to FY2024?

## Run locally

Requires Python 3.8+ and no dependencies, network, or credentials.

```sh
python3 -B demo.py
```

Run the controls with `python3 -B -m unittest -v`.

## What this demonstrates

- `fixture.json` contains three annual observations and summaries of evidence from official filings. Amounts are USD millions. Filing year, fiscal period, reporting scope, and source location are kept separate.
- `demo.py` selects a unique pair from the later filing with the same company, metric, scope, unit, and full-year periods. The pair must be linked to both scope and amount evidence. Python then calculates the change or emits a warning.
- `test_demo.py` keeps expected answers separate and checks that a missing comparable record or scope note does not produce a percentage.

Mixing 32,681 from the FY2023 report with 24,575 from the FY2024 filing gives about −24.80%, but those amounts cover different operations. The FY2024 filing shows 24,610 and 24,575 on the same continuing-operations basis, giving −0.14%. This is not organic growth. The FY2023 amount was valid for its original reporting scope.

The rule-based control was implemented and tested. The evidence links are manually curated, so the test is not proof of automatic scope discovery. The adaptive agent is proposed and was not run. A future fair comparison would give both branches the same records, evidence access, and calculation, with the model free to choose up to two evidence lookups or abstain. This demo has no live API, connected model, valuation, or performance benchmark. “Multi-source” here means filing observations plus table and note evidence, not independent providers.

## Official sources

- [3M FY2023 Annual Report — Consolidated Statement of Income (Loss)](https://www.sec.gov/Archives/edgar/data/66740/000130817924000309/mmm4298631-ars.pdf)
- [3M FY2024 Form 10-K — income statement, Note 2 and Note 3](https://www.sec.gov/Archives/edgar/data/66740/000006674025000006/mmm-20241231.htm)

## Extended financial-input checks

The comparison engine now lives in `comparison.py`, independently of terminal presentation. The same rule supports 3M's calendar fiscal years and Apple's 52/53-week fiscal years. It requires consecutive full-year date ranges, matching issuer and units, the requested scope, and evidence for both amounts. Missing or ambiguous evidence produces a warning with no percentage.

```sh
python3 -B demo.py --company Apple --scope consolidated --metric net_sales --metric operating_income
python3 -B demo.py --company Apple --scope consolidated --metric operating_income --json
python3 -B -m unittest -v
```

Apple's FY2024 filing shows consolidated net sales up 2.02% and operating income up 7.80% from FY2023. These are reported year-over-year changes, not growth adjusted for the extra week in FY2023. Apple is an additional documented example, not an independent accuracy benchmark. The offline fixture was checked against the [FY2024 Form 10-K](https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm) and [SEC Company Facts](https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json). No network requests are made by the demo itself.

JSON output includes the selected records, filing and evidence on success. The process exits with status 1 if any requested metric cannot be compared. Source mapping is still manually curated. A model, automatic document parsing, and a valuation engine remain outside this version.
