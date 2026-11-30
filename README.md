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
