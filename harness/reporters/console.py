"""
Rich terminal reporter.

Prints a colour-coded summary table and per-case details to stdout.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from harness.reporters.base import BaseReporter

if TYPE_CHECKING:
    from harness.core.config import ReportConfig
    from harness.core.models import EvalResult, HarnessReport


class ConsoleReporter(BaseReporter):
    async def write(self, report: "HarnessReport") -> None:
        try:
            from rich.console import Console
            from rich.table import Table
            from rich import box
            from rich.text import Text
        except ImportError:
            print(report.summary())
            return

        console = Console()
        run = report.eval_run

        console.print()
        console.rule("[bold cyan]Agent Evaluation Report[/bold cyan]")
        console.print(f"  Run ID    : [dim]{run.run_id}[/dim]")
        console.print(f"  Status    : [bold]{'[green]COMPLETED' if run.pass_rate == 1.0 else '[yellow]COMPLETED WITH FAILURES'}[/bold]")
        console.print(f"  Cases     : {run.total_cases}")
        console.print(
            f"  Pass Rate : [{'green' if run.pass_rate == 1.0 else 'red'}]{run.pass_rate:.1%}[/]"
            f" ({run.passed_cases}/{run.total_cases})"
        )
        console.print(f"  Avg Score : {run.avg_score:.3f}")
        if run.avg_latency_ms:
            console.print(f"  Avg Latency: {run.avg_latency_ms:.0f} ms")
        console.print()

        # Per-metric averages
        metric_scores = run.per_metric_scores()
        if metric_scores:
            console.print("[bold]Per-Metric Averages:[/bold]")
            for metric, score in sorted(metric_scores.items()):
                colour = "green" if score >= 0.8 else "yellow" if score >= 0.5 else "red"
                console.print(f"  {metric:<45} [{colour}]{score:.3f}[/{colour}]")
            console.print()

        # Per-case table
        table = Table(box=box.ROUNDED, show_lines=False)
        table.add_column("Case ID", style="dim", max_width=30)
        table.add_column("Name", max_width=35)
        table.add_column("Score", justify="right")
        table.add_column("Latency", justify="right")
        table.add_column("Status", justify="center")

        for result in run.results:
            status_text = Text("PASS", style="bold green") if result.passed else Text("FAIL", style="bold red")
            score_colour = "green" if result.overall_score >= 0.8 else "yellow" if result.overall_score >= 0.5 else "red"
            latency = f"{result.latency_ms:.0f}ms" if result.latency_ms else "-"
            table.add_row(
                result.eval_case_id[:28],
                (result.eval_case_name or "")[:33],
                f"[{score_colour}]{result.overall_score:.3f}[/{score_colour}]",
                latency,
                status_text,
            )

        console.print(table)

        # Print failures in detail
        failures = [r for r in run.results if not r.passed]
        if failures:
            console.print()
            console.rule("[bold red]Failures[/bold red]")
            for result in failures:
                console.print(f"\n[bold red]✗ {result.eval_case_id}[/bold red] ({result.eval_case_name})")
                for tr in result.turn_results:
                    for ms in tr.metric_scores:
                        if not ms.passed:
                            console.print(
                                f"  [yellow]{ms.name}[/yellow]: {ms.value:.3f} < {ms.threshold:.3f}"
                            )
                            if ms.reasoning:
                                console.print(f"    [dim]{ms.reasoning}[/dim]")
                for err in result.errors:
                    console.print(f"  [red]Error: {err}[/red]")
        console.print()
