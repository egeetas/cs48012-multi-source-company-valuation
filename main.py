"""
Multi-Source Company Valuation Agent — v2
==========================================
CLI with rich output for demo presentation.

Usage:
  python main.py              # Interactive mode
  python main.py AAPL         # Direct ticker
  DEMO_MODE=true python main.py AAPL   # Offline demo (no API key needed)

Environment:
  OPENAI_API_KEY   — OpenAI API key (or set DEMO_MODE=true)
  DEMO_MODE=true   — Run with mock LLM (cached AAPL data)
  EDGAR_USER_AGENT — Custom User-Agent for SEC EDGAR
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.tree import Tree
from rich.markdown import Markdown

load_dotenv()

console = Console()

# ─── Header & Architecture ────────────────────────────────────

def print_header():
    console.print()
    console.print(Panel.fit(
        "[bold cyan]Multi-Source Company Valuation Agent[/bold cyan]\n"
        "[dim]v2 — Deterministic Tools + Bounded ReAct + Grounded Verification[/dim]\n"
        "[dim]CS48012 Agentic AI Systems · Sabancı University[/dim]",
        border_style="cyan",
    ))
    console.print()


def print_architecture():
    tree = Tree("[bold]Pipeline Architecture[/bold]", guide_style="dim")

    t1 = tree.add("[cyan]Deterministic Tools (0 tokens)[/cyan]")
    t1.add("EDGAR Client → fetch SEC data")
    t1.add("XBRL Normalizer → canonical financials")
    t1.add("Anomaly Scanner → detect outliers")
    t1.add("Filing Search → 10-K section lookup")
    t1.add("DCF Engine → discounted cash flow")
    t1.add("Multiples Engine → comparable valuation")
    t1.add("Ratio Calculator → financial ratios")
    t1.add("Code-only Baseline → System A (no LLM)")

    t2 = tree.add("[yellow]Gates (zero-token guardrails)[/yellow]")
    t2.add("G1: Schema + A=L+E identity check")
    t2.add("G2: Assumption bounds & consistency (3 checks, up to 2 revisions)")
    t2.add("G3: Report contains text")

    t3 = tree.add("[green]Agentic Components[/green]")
    t3.add("Filing Analyst — ReAct agent (≤8 tool calls)")
    t3.add("Assumption Generator — LLM call #1")
    t3.add("Report Writer — LLM call #2")

    console.print(tree)
    console.print()


# ─── Result Display ───────────────────────────────────────────

def print_financials(financials: dict):
    """Display key financial metrics in a table."""
    fins = financials.get("financials", {})
    if not fins:
        return

    table = Table(title="Key Financial Metrics", border_style="blue")
    table.add_column("Metric", style="cyan", width=25)
    table.add_column("Value", justify="right", width=20)
    table.add_column("Period", width=12)
    table.add_column("XBRL Source", style="dim", width=30)

    for key, data in sorted(fins.items()):
        if not isinstance(data, dict) or "value" not in data:
            continue
        val = data["value"]
        if abs(val) > 1e9:
            formatted = f"${val/1e9:,.2f}B"
        elif abs(val) > 1e6:
            formatted = f"${val/1e6:,.2f}M"
        elif abs(val) > 1e3:
            formatted = f"${val/1e3:,.1f}K"
        else:
            formatted = f"{val:,.2f}"

        table.add_row(
            key.replace("_", " ").title(),
            formatted,
            data.get("period_end", "")[:10],
            data.get("xbrl_concept", "")[:30],
        )

    console.print(table)
    console.print()


def print_valuation(valuation: dict):
    """Display valuation results."""
    if not valuation:
        return

    dcf = valuation.get("dcf", {})
    if dcf and "error" not in dcf:
        table = Table(title="DCF Valuation", border_style="green")
        table.add_column("Component", style="cyan", width=30)
        table.add_column("Value", justify="right", width=20)

        table.add_row("Enterprise Value", f"${dcf.get('enterprise_value', 0):,.0f}")
        table.add_row("[bold]Equity Value / Share[/bold]",
                      f"[bold green]${dcf.get('equity_value_per_share', 0):,.2f}[/bold green]")
        table.add_row("PV of Projected FCFs", f"${dcf.get('pv_of_projected_fcfs', 0):,.0f}")
        table.add_row("PV of Terminal Value", f"${dcf.get('pv_of_terminal_value', 0):,.0f}")

        # Assumptions
        assumptions = dcf.get("assumptions_used", {})
        table.add_row("", "")
        table.add_row("[dim]Growth Rate[/dim]", f"[dim]{assumptions.get('growth_rate', 'N/A')}[/dim]")
        table.add_row("[dim]Discount Rate[/dim]", f"[dim]{assumptions.get('discount_rate', 'N/A')}[/dim]")
        table.add_row("[dim]Terminal Growth[/dim]", f"[dim]{assumptions.get('terminal_growth_rate', 'N/A')}[/dim]")

        console.print(table)
        console.print()

    # Projected cash flows
    projected = dcf.get("projected_cash_flows", [])
    if projected:
        table = Table(title="Projected Cash Flows", border_style="blue")
        table.add_column("Year", justify="center", width=8)
        table.add_column("Projected FCF", justify="right", width=18)
        table.add_column("Present Value", justify="right", width=18)

        for p in projected:
            table.add_row(
                str(p["year"]),
                f"${p['projected_fcf']:,.0f}",
                f"${p['present_value']:,.0f}",
            )
        console.print(table)
        console.print()

    # Multiples
    for method in ["ev_sales", "pe_ratio", "pb_vs_roe"]:
        mult = valuation.get(method, {})
        if mult and "error" not in mult:
            label = method.replace("_", " ").upper()
            if "implied_share_price" in mult:
                console.print(f"  [dim]{label}:[/dim] ${mult['implied_share_price']:,.2f}/share "
                              f"(multiple: {mult.get('multiple_used', 'N/A')}×)")
            elif "implied_per_share" in mult:
                console.print(f"  [dim]{label}:[/dim] ${mult['implied_per_share']:,.2f}/share "
                              f"(multiple: {mult.get('multiple_used', 'N/A')}×)")
            elif "implied_enterprise_value" in mult:
                console.print(f"  [dim]{label}:[/dim] Enterprise value ${mult['implied_enterprise_value']:,.0f}")

    # Ratios
    ratios = valuation.get("ratios", {})
    if ratios:
        console.print()
        table = Table(title="Financial Ratios", border_style="magenta")
        table.add_column("Ratio", style="cyan", width=25)
        table.add_column("Value", justify="right", width=15)

        for key, val in sorted(ratios.items()):
            label = key.replace("_", " ").title()
            if "margin" in key or "intensity" in key or "ratio" in key.lower() \
               or key in ("roa", "roe", "equity_ratio", "ocf_to_revenue"):
                table.add_row(label, f"{val:.2f}%")
            else:
                table.add_row(label, f"{val:.2f}")

        console.print(table)
    console.print()


def print_trace(trace: list):
    """Display agent execution trace."""
    if not trace:
        return

    console.print(Panel.fit("[bold]Execution Trace[/bold]", border_style="dim"))
    for line in trace:
        if line.startswith("[G1]") or line.startswith("[G2]") or line.startswith("[G3]"):
            if "✓" in line:
                console.print(f"  [green]{line}[/green]")
            else:
                console.print(f"  [yellow]{line}[/yellow]")
        elif line.startswith("[BASELINE]"):
            console.print(f"  [red]{line}[/red]")
        elif line.startswith("[TOOL"):
            console.print(f"  [dim]{line}[/dim]")
        else:
            console.print(f"  {line}")
    console.print()


def print_anomalies(anomalies: list):
    """Display detected anomalies."""
    if not anomalies:
        console.print("  [green]No anomalies detected[/green]")
        return

    for a in anomalies:
        severity = a.get("severity", "low")
        color = {"high": "red", "medium": "yellow", "low": "dim"}.get(severity, "dim")
        console.print(f"  [{color}][{severity.upper()}][/{color}] {a.get('description', '')}")
    console.print()


def print_plan(plan: dict):
    """Display Filing Analyst's valuation plan."""
    if not plan:
        return

    console.print(Panel.fit("[bold]Valuation Plan (Filing Analyst)[/bold]", border_style="yellow"))
    console.print(f"  Archetype: [bold]{plan.get('archetype', 'N/A')}[/bold]")

    methods = plan.get("methods", [])
    if methods:
        console.print(f"  Methods:   {', '.join(str(m) for m in methods)}")

    peers = plan.get("peers", [])
    if peers:
        peer_str = ", ".join(p.get("ticker", "?") if isinstance(p, dict) else str(p) for p in peers)
        console.print(f"  Peers:     {peer_str}")

    adjustments = plan.get("adjustments", [])
    if adjustments:
        console.print(f"  Adjustments: {len(adjustments)}")
        for adj in adjustments[:3]:
            if isinstance(adj, dict):
                console.print(f"    - {adj.get('metric', '?')}: {adj.get('rationale', '')[:60]}")
    console.print()


# ─── Main ─────────────────────────────────────────────────────

def main():
    print_header()
    print_architecture()

    # Get ticker
    if len(sys.argv) > 1:
        ticker = sys.argv[1].upper()
    else:
        ticker = console.input("[bold cyan]Enter ticker symbol:[/bold cyan] ").strip().upper()

    if not ticker:
        console.print("[red]No ticker provided. Exiting.[/red]")
        return

    # Check mode
    demo = os.getenv("DEMO_MODE", "false").lower() == "true"
    api_key = os.getenv("OPENAI_API_KEY", "")

    if demo:
        console.print(f"[yellow]⚡ DEMO MODE — using cached data and mock LLM[/yellow]")
    elif not api_key:
        console.print("[yellow]No OPENAI_API_KEY found. Switching to DEMO_MODE.[/yellow]")
        demo = True
    console.print()

    # Import and run
    from src.agents import run_valuation

    console.print(f"[bold]Analyzing {ticker}...[/bold]")
    console.print()

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        task = progress.add_task("Running valuation pipeline...", total=None)
        result = run_valuation(ticker, demo_mode=demo)
        progress.update(task, completed=True, description="Pipeline complete!")

    console.print()

    # Display results by stage
    console.rule("[bold cyan]Stage 1: Data Acquisition & Validation[/bold cyan]")
    console.print()
    print_financials(result.get("financials", {}))

    # G1 violations
    g1 = result.get("g1_violations", [])
    if g1:
        console.print("[yellow]G1 Gate Violations:[/yellow]")
        for v in g1:
            console.print(f"  [{v.get('severity', '?')}] {v.get('description', '')}")
        console.print()
    else:
        console.print("[green]G1 Gate: ✓ Schema valid, A=L+E holds[/green]")
    console.print()

    console.rule("[bold cyan]Stage 2: Anomaly Detection[/bold cyan]")
    console.print()
    print_anomalies(result.get("anomalies", []))

    console.rule("[bold cyan]Stage 3: Filing Analyst (ReAct Agent)[/bold cyan]")
    console.print()

    # Show ReAct agent tool calls (from trace)
    trace = result.get("trace", [])
    react_calls = [t for t in trace if t.startswith("[TOOL ") or t.startswith("[DONE]") or t.startswith("[DEMO]")]
    if react_calls:
        console.print(Panel.fit("[bold]ReAct Agent Trace[/bold]", border_style="magenta"))
        for line in react_calls:
            if line.startswith("[TOOL"):
                console.print(f"  [magenta]{line}[/magenta]")
            elif line.startswith("[DONE]"):
                console.print(f"  [green]{line}[/green]")
            else:
                console.print(f"  [dim]{line}[/dim]")
        console.print()

    print_plan(result.get("plan", {}))

    console.rule("[bold cyan]Stage 4: Assumption Generation & Verification[/bold cyan]")
    console.print()
    assumptions = result.get("assumptions", {})
    console.print(f"  Growth Rate:          {assumptions.get('growth_rate', 'N/A')}")
    console.print(f"  Discount Rate (WACC): {assumptions.get('discount_rate', 'N/A')}")
    console.print(f"  Terminal Growth:      {assumptions.get('terminal_growth_rate', 'N/A')}")
    if assumptions.get("reasoning"):
        console.print(f"  Reasoning: [dim]{assumptions['reasoning'][:100]}...[/dim]")
    console.print()

    g2 = result.get("g2_violations", [])
    iteration = result.get("iteration", 0)
    if g2:
        console.print(f"[yellow]G2 Gate: {len(g2)} violations after {iteration} iteration(s)[/yellow]")
    else:
        console.print(f"[green]G2 Gate: ✓ Assumptions verified (iteration {iteration})[/green]")
    console.print()

    console.rule("[bold cyan]Stage 5: Valuation Engine[/bold cyan]")
    console.print()
    print_valuation(result.get("valuation", {}))
    for method, error in result.get("valuation_method_errors", {}).items():
        console.print(f"[yellow]{method.upper()} · {error}[/yellow]")

    console.rule("[bold cyan]Stage 6: Report[/bold cyan]")
    console.print()
    report = result.get("report", "")
    if report:
        console.print(Markdown(report))
    console.print()

    # G3
    g3 = result.get("g3_violations", [])
    if g3:
        console.print(f"[yellow]G3 Gate: {len(g3)} report presence issues[/yellow]")
    else:
        console.print("[green]G3 Gate: ✓ Report present[/green]")
    console.print()

    # Trace
    console.rule("[bold dim]Execution Trace[/bold dim]")
    print_trace(result.get("trace", []))

    # Save report
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    report_file = data_dir / f"{ticker.lower()}_valuation_report.json"

    output = {
        "ticker": ticker,
        "timestamp": datetime.now().isoformat(),
        "mode": "demo" if demo else "live",
        "financials": result.get("financials", {}),
        "plan": result.get("plan", {}),
        "assumptions": result.get("assumptions", {}),
        "valuation": result.get("valuation", {}),
        "baseline": result.get("baseline", {}),
        "valuation_method_errors": result.get("valuation_method_errors", {}),
        "anomalies": result.get("anomalies", []),
        "report": report,
        "g1_violations": result.get("g1_violations", []),
        "g2_violations": result.get("g2_violations", []),
        "g3_violations": result.get("g3_violations", []),
        "trace": result.get("trace", []),
    }

    report_file.write_text(json.dumps(output, indent=2, default=str))
    console.print(f"[dim]Report saved to {report_file}[/dim]")
    console.print()


if __name__ == "__main__":
    main()
