"""
agent-eval CLI

Commands:
  run       — run an evaluation suite
  validate  — validate a dataset file without running evals
  convert   — convert between dataset formats
  report    — re-render reports from a saved JSON result
  init      — scaffold a new harness project
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

app = typer.Typer(
    name="agent-eval",
    help="Enterprise-grade test harness for AI agent applications.",
    add_completion=False,
)
console = Console()


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


@app.command()
def run(
    dataset: Optional[Path] = typer.Argument(None, help="Dataset file or directory (omit to use datasets.sources in harness.yaml)."),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Path to harness.yaml config."),
    # ADK agent
    agent_module: Optional[str] = typer.Option(None, "--agent", "-a", help="Python module path of ADK agent."),
    agent_name: Optional[str] = typer.Option(None, "--agent-name", help="Agent variable name in module."),
    # A2A remote agent
    a2a_url: Optional[str] = typer.Option(None, "--a2a-url", help="Base URL of a remote A2A agent (e.g. https://my-agent.example.com)."),
    a2a_api_key: Optional[str] = typer.Option(None, "--a2a-api-key", envvar="A2A_API_KEY", help="API key for A2A agent authentication."),
    a2a_bearer: Optional[str] = typer.Option(None, "--a2a-bearer", envvar="A2A_BEARER_TOKEN", help="Bearer token for A2A agent."),
    a2a_no_stream: bool = typer.Option(False, "--a2a-no-stream", help="Disable SSE streaming; use polling instead."),
    # Runner options
    num_runs: int = typer.Option(1, "--num-runs", "-n", help="Number of runs per case (for non-determinism)."),
    concurrency: int = typer.Option(4, "--concurrency", "-j", help="Max parallel eval cases."),
    tags: Optional[str] = typer.Option(None, "--tags", help="Filter by comma-separated tags."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o", help="Directory for report files."),
    formats: str = typer.Option("console,json", "--formats", "-f", help="Output formats: console,json,html,junit."),
    fail_threshold: float = typer.Option(1.0, "--fail-threshold", help="Pass rate below which CLI exits non-zero."),
    enable_llm_judge: bool = typer.Option(False, "--llm-judge", help="Enable LLM-as-judge evaluators."),
    judge_provider: str = typer.Option("google", "--judge-provider", help="LLM judge provider: google|openai|anthropic."),
    judge_model: str = typer.Option("gemini-2.0-flash", "--judge-model", help="Model for LLM judge."),
) -> None:
    """Run an evaluation suite against an ADK agent or remote A2A endpoint."""
    from harness.core.config import (
        HarnessConfig,
        AgentConfig,
        RunnerConfig,
        EvaluatorConfig,
        ReportConfig,
        LLMJudgeConfig,
    )
    from harness.core.runner import HarnessRunner
    from harness.loaders.dataset import DatasetLoader

    # Build config
    if config and config.exists():
        cfg = HarnessConfig.from_file(config)
    else:
        cfg = HarnessConfig()

    # Apply CLI overrides — ADK
    if agent_module:
        cfg.agent.adk_module = agent_module
    if agent_name:
        cfg.agent.adk_agent_name = agent_name

    # Apply CLI overrides — A2A
    if a2a_url:
        cfg.agent.a2a.base_url = a2a_url
    if a2a_api_key:
        from pydantic import SecretStr
        cfg.agent.a2a.api_key = SecretStr(a2a_api_key)
    if a2a_bearer:
        from pydantic import SecretStr
        cfg.agent.a2a.bearer_token = SecretStr(a2a_bearer)
    if a2a_no_stream:
        cfg.agent.a2a.prefer_streaming = False

    cfg.runner.num_runs = num_runs
    cfg.runner.max_concurrency = concurrency
    cfg.report.fail_threshold = fail_threshold
    cfg.report.formats = [f.strip() for f in formats.split(",")]  # type: ignore[assignment]
    if output_dir:
        cfg.report.output_dir = output_dir
    if enable_llm_judge:
        cfg.evaluators.llm_response_quality = True
        cfg.evaluators.task_success = True
        cfg.judge.provider = judge_provider  # type: ignore[assignment]
        cfg.judge.model = judge_model

    runner = HarnessRunner(cfg)

    # ── Dataset resolution ────────────────────────────────────────────
    # Priority: CLI arg > harness.yaml datasets.sources > error
    if dataset:
        try:
            eval_dataset = DatasetLoader.load(dataset)
        except Exception as exc:
            console.print(f"[red]Error loading dataset: {exc}[/red]")
            raise typer.Exit(1)

        # Apply CLI tag/id filters
        if tags:
            for tag in (t.strip() for t in tags.split(",")):
                eval_dataset = eval_dataset.filter_by_tag(tag)

        console.print(f"[cyan]Loaded {len(eval_dataset)} eval cases from {dataset}[/cyan]")
        report = asyncio.run(runner.run(eval_dataset))
    else:
        # Zero-argument mode: datasets declared in harness.yaml
        if not cfg.datasets.sources:
            console.print(
                "[red]No dataset specified. Either pass a path argument or declare "
                "'datasets.sources' in harness.yaml.[/red]"
            )
            raise typer.Exit(1)
        console.print("[cyan]Using datasets declared in harness.yaml[/cyan]")
        report = asyncio.run(runner.run_from_config())

    # Exit code
    if report.eval_run.pass_rate < fail_threshold:
        console.print(
            f"[red]Pass rate {report.eval_run.pass_rate:.1%} < "
            f"fail threshold {fail_threshold:.1%}[/red]"
        )
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


@app.command()
def validate(
    dataset: Path = typer.Argument(..., help="Dataset file to validate."),
) -> None:
    """Validate a dataset file schema without running any evals."""
    from harness.loaders.dataset import DatasetLoader

    try:
        ds = DatasetLoader.load(dataset)
        console.print(f"[green]✓ Valid dataset: {len(ds)} case(s)[/green]")
        for case in ds.eval_cases:
            console.print(
                f"  [dim]{case.eval_id}[/dim]: {case.num_turns} turn(s)"
                f"{' [multi-turn]' if case.is_multi_turn else ''}"
            )
    except Exception as exc:
        console.print(f"[red]✗ Invalid dataset: {exc}[/red]")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# ping — discover an A2A agent card
# ---------------------------------------------------------------------------


@app.command()
def ping(
    url: str = typer.Argument(..., help="Base URL of the remote A2A agent."),
    api_key: Optional[str] = typer.Option(None, "--api-key", envvar="A2A_API_KEY"),
    bearer: Optional[str] = typer.Option(None, "--bearer", envvar="A2A_BEARER_TOKEN"),
) -> None:
    """Fetch and display an A2A agent card from /.well-known/agent.json."""
    from harness.integrations.a2a import A2AClient

    async def _ping() -> None:
        client = A2AClient(url, api_key=api_key, bearer_token=bearer)
        card = await client.get_agent_card()
        console.print(f"\n[bold cyan]Agent Card: {card.name}[/bold cyan]")
        console.print(f"  URL         : {card.url or url}")
        console.print(f"  Version     : {card.version}")
        console.print(f"  Description : {card.description}")
        console.print(f"  Streaming   : {'[green]yes' if card.supports_streaming else '[red]no'}[/]")
        console.print(f"  Push notifs : {'[green]yes' if card.supports_push_notifications else '[red]no'}[/]")
        if card.skills:
            console.print("  Skills:")
            for skill in card.skills:
                console.print(f"    • {skill.get('name', '?')} — {skill.get('description', '')}")
        console.print()

    try:
        asyncio.run(_ping())
    except Exception as exc:
        console.print(f"[red]Could not reach agent at {url}: {exc}[/red]")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# convert
# ---------------------------------------------------------------------------


@app.command()
def convert(
    source: Path = typer.Argument(..., help="Source dataset file."),
    output: Path = typer.Argument(..., help="Output file path (.json, .yaml, .jsonl, .csv)."),
) -> None:
    """Convert a dataset from one format to another."""
    from harness.loaders.dataset import DatasetLoader
    import yaml

    ds = DatasetLoader.load(source)
    suffix = output.suffix.lower()

    if suffix == ".json":
        output.write_text(
            json.dumps(ds.model_dump(mode="json"), indent=2), encoding="utf-8"
        )
    elif suffix in (".yaml", ".yml"):
        output.write_text(
            yaml.dump(ds.model_dump(mode="json"), allow_unicode=True), encoding="utf-8"
        )
    elif suffix == ".jsonl":
        lines = [
            json.dumps(case.model_dump(mode="json")) for case in ds.eval_cases
        ]
        output.write_text("\n".join(lines), encoding="utf-8")
    elif suffix == ".csv":
        import csv
        with output.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f, fieldnames=["eval_id", "user_input", "expected_output", "expected_tools", "tags"]
            )
            writer.writeheader()
            for case in ds.eval_cases:
                if case.conversation:
                    turn = case.conversation[0]
                    writer.writerow({
                        "eval_id": case.eval_id,
                        "user_input": turn.user_content.text,
                        "expected_output": turn.final_response.text if turn.final_response else "",
                        "expected_tools": ",".join(t.name for t in turn.tool_uses),
                        "tags": ",".join(case.tags),
                    })
    else:
        console.print(f"[red]Unsupported output format: {suffix}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]Converted {len(ds)} cases → {output}[/green]")


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


@app.command()
def report(
    result_file: Path = typer.Argument(..., help="Path to JSON eval result file."),
    formats: str = typer.Option("console,html", "--formats", "-f"),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o"),
) -> None:
    """Re-render reports from a saved JSON result file."""
    from harness.core.models import HarnessReport
    from harness.core.config import ReportConfig
    from harness.reporters.console import ConsoleReporter
    from harness.reporters.html_reporter import HtmlReporter
    from harness.reporters.junit_reporter import JUnitReporter

    raw = json.loads(result_file.read_text(encoding="utf-8"))
    harness_report = HarnessReport.model_validate(raw)

    report_cfg = ReportConfig(
        output_dir=output_dir or result_file.parent,
        formats=formats.split(","),  # type: ignore[arg-type]
    )
    reporter_map = {
        "console": ConsoleReporter,
        "html": HtmlReporter,
        "junit": JUnitReporter,
    }
    for fmt in report_cfg.formats:
        cls = reporter_map.get(fmt)
        if cls:
            asyncio.run(cls(report_cfg).write(harness_report))


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------


@app.command()
def init(
    project_dir: Path = typer.Argument(Path("."), help="Directory to initialise."),
) -> None:
    """Scaffold a new harness project with example files."""
    import textwrap

    project_dir.mkdir(parents=True, exist_ok=True)
    evals_dir = project_dir / "evals"
    evals_dir.mkdir(exist_ok=True)

    # harness.yaml
    config_content = textwrap.dedent("""\
        agent:
          adk_module: "my_agent.agent"   # Python module exposing root_agent

        runner:
          num_runs: 1
          max_concurrency: 4
          case_timeout_s: 60.0

        evaluators:
          tool_trajectory: true
          tool_trajectory_threshold: 1.0
          response_similarity: true
          response_similarity_threshold: 0.7

        report:
          output_dir: ./eval-results
          formats: [console, json, html, junit]
          fail_threshold: 1.0
    """)
    (project_dir / "harness.yaml").write_text(config_content, encoding="utf-8")

    # Example .test.json
    example_eval = {
        "eval_set_id": "example_eval_set",
        "eval_cases": [
            {
                "eval_id": "case_001",
                "name": "Basic greeting",
                "session_input": {"app_name": "my_agent", "user_id": "test_user", "state": {}},
                "conversation": [
                    {
                        "invocation_id": "inv_001",
                        "user_content": {"role": "user", "parts": [{"text": "Hello, what can you do?"}]},
                        "final_response": {"role": "model", "parts": [{"text": "I can help you with many tasks."}]},
                        "intermediate_data": {"tool_uses": [], "intermediate_responses": []},
                    }
                ],
            }
        ],
    }
    (evals_dir / "example.test.json").write_text(
        json.dumps(example_eval, indent=2), encoding="utf-8"
    )

    console.print(f"[green]✓ Harness project scaffolded in {project_dir}[/green]")
    console.print("  Edit [bold]harness.yaml[/bold] to point to your agent.")
    console.print("  Add eval cases to [bold]evals/[/bold].")
    console.print("  Run: [bold]agent-eval run evals/[/bold]")


# ---------------------------------------------------------------------------
# baseline — promote / compare / clear
# ---------------------------------------------------------------------------

baseline_app = typer.Typer(name="baseline", help="Manage eval baselines for regression detection.")
app.add_typer(baseline_app)


@baseline_app.command("promote")
def baseline_promote(
    result_file: Path = typer.Argument(..., help="JSON eval report to promote as new baseline."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o"),
) -> None:
    """Promote a passing eval run as the new baseline."""
    from harness.core.models import HarnessReport
    from harness.core.baseline import BaselineStore

    raw = json.loads(result_file.read_text(encoding="utf-8"))
    harness_report = HarnessReport.model_validate(raw)

    out = output_dir or result_file.parent
    store = BaselineStore(output_dir=out)
    store.promote(harness_report)
    console.print(f"[green]✓ Baseline promoted → {store.path}[/green]")


@baseline_app.command("compare")
def baseline_compare(
    result_file: Path = typer.Argument(..., help="JSON eval report to compare against baseline."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o"),
    threshold: float = typer.Option(0.05, "--threshold", "-t", help="Regression threshold (score drop)."),
) -> None:
    """Compare an eval report against the stored baseline."""
    from harness.core.models import HarnessReport
    from harness.core.baseline import BaselineStore

    raw = json.loads(result_file.read_text(encoding="utf-8"))
    harness_report = HarnessReport.model_validate(raw)

    out = output_dir or result_file.parent
    store = BaselineStore(output_dir=out, regression_threshold=threshold)

    if not store.exists:
        console.print("[yellow]No baseline found. Use 'agent-eval baseline promote <report>' to set one.[/yellow]")
        return

    reg = store.compare(harness_report)
    console.print(reg.summary())
    if reg.has_regressions:
        raise typer.Exit(1)


@baseline_app.command("clear")
def baseline_clear(
    output_dir: Path = typer.Option(Path("eval-results"), "--output-dir", "-o"),
) -> None:
    """Remove the stored baseline."""
    from harness.core.baseline import BaselineStore
    store = BaselineStore(output_dir=output_dir)
    if store.path.exists():
        store.path.unlink()
        console.print("[green]Baseline cleared.[/green]")
    else:
        console.print("[yellow]No baseline found.[/yellow]")


# ---------------------------------------------------------------------------
# ab-compare — run A/B comparison between two configs
# ---------------------------------------------------------------------------


@app.command("ab-compare")
def ab_compare(
    dataset: Path = typer.Argument(..., help="Dataset file to evaluate."),
    config_a: Path = typer.Option(..., "--config-a", help="harness.yaml for variant A."),
    config_b: Path = typer.Option(..., "--config-b", help="harness.yaml for variant B."),
    label_a: str = typer.Option("A", "--label-a", help="Name for variant A."),
    label_b: str = typer.Option("B", "--label-b", help="Name for variant B."),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir", "-o"),
) -> None:
    """Run an A/B comparison between two agent configurations on the same dataset."""
    from harness.core.config import HarnessConfig
    from harness.core.ab_runner import ABRunner
    from harness.loaders.dataset import DatasetLoader

    cfg_a = HarnessConfig.from_file(config_a)
    cfg_b = HarnessConfig.from_file(config_b)

    eval_dataset = DatasetLoader.load(dataset)
    runner = ABRunner(config_a=cfg_a, config_b=cfg_b, label_a=label_a, label_b=label_b)

    result = asyncio.run(runner.run(eval_dataset))
    console.print(result.summary())

    out = output_dir or Path("eval-results/ab")
    result.save(out)
    console.print(f"[green]A/B report saved → {out}/ab-comparison.json[/green]")

    if result.wins_b < result.wins_a:
        console.print(f"[yellow]WARNING: {label_b} performed worse than {label_a}[/yellow]")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# scrub — redact PII from a dataset file
# ---------------------------------------------------------------------------


@app.command()
def scrub(
    dataset: Path = typer.Argument(..., help="Dataset file to scrub."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output path (default: <input>-scrubbed.json)."),
    patterns: Optional[str] = typer.Option(None, "--patterns", help="Comma-separated PII patterns to enable."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Report PII findings without writing output."),
) -> None:
    """Redact PII from an eval dataset file."""
    from harness.core.pii_scrubber import PIIScrubber
    from harness.loaders.dataset import DatasetLoader

    enabled = [p.strip() for p in patterns.split(",")] if patterns else None
    scrubber = PIIScrubber(enabled_patterns=enabled)
    ds = DatasetLoader.load(dataset)

    if dry_run:
        findings = 0
        for case in ds.eval_cases:
            for turn in case.conversation:
                for msg in turn.messages:
                    hits = scrubber.find_pii(msg.text or "")
                    if hits:
                        findings += len(hits)
                        for h in hits:
                            console.print(f"  [{h['rule']}] {case.eval_id}: {h['match']!r}")
        console.print(f"\n[cyan]Found {findings} PII hit(s) (dry-run, no changes written)[/cyan]")
        return

    clean = scrubber.scrub_dataset(ds)
    out = output or dataset.with_name(dataset.stem + "-scrubbed.json")
    out.write_text(json.dumps(clean.model_dump(mode="json"), indent=2), encoding="utf-8")
    console.print(f"[green]✓ Scrubbed dataset written → {out}[/green]")


# ---------------------------------------------------------------------------
# registry — dataset registry commands
# ---------------------------------------------------------------------------

registry_app = typer.Typer(name="registry", help="Manage the eval dataset registry.")
app.add_typer(registry_app)


@registry_app.command("register")
def registry_register(
    dataset: Path = typer.Argument(..., help="Dataset file to register."),
    name: Optional[str] = typer.Option(None, "--name", "-n", help="Dataset name (default: file stem)."),
    version: str = typer.Option("1.0.0", "--version", "-v"),
    description: str = typer.Option("", "--description", "-d"),
    tags: Optional[str] = typer.Option(None, "--tags", help="Comma-separated tags."),
    author: str = typer.Option("", "--author"),
    note: str = typer.Option("", "--note", help="Change log note."),
    output_dir: Path = typer.Option(Path("eval-results"), "--output-dir", "-o"),
) -> None:
    """Register or update a dataset in the registry."""
    from harness.core.dataset_registry import DatasetRegistry

    registry = DatasetRegistry(output_dir)
    ds_name = name or dataset.stem
    tag_list = [t.strip() for t in tags.split(",")] if tags else []

    entry = registry.register(
        name=ds_name,
        path=dataset,
        version=version,
        description=description,
        tags=tag_list,
        author=author,
        change_note=note,
    )
    console.print(f"[green]✓ Registered '{entry.name}' v{entry.version} (sha256: {entry.sha256[:12]}...)[/green]")


@registry_app.command("list")
def registry_list(
    output_dir: Path = typer.Option(Path("eval-results"), "--output-dir", "-o"),
) -> None:
    """List all registered datasets."""
    from harness.core.dataset_registry import DatasetRegistry

    registry = DatasetRegistry(output_dir)
    datasets = registry.list_datasets()
    if not datasets:
        console.print("[yellow]No datasets registered. Use 'agent-eval registry register <file>'[/yellow]")
        return
    for ds in datasets:
        console.print(
            f"  [bold]{ds['name']}[/bold] v{ds['latest_version']}"
            f"  [dim]{ds['description'] or '—'}[/dim]"
            f"  tags=[cyan]{','.join(ds['tags']) or 'none'}[/cyan]"
        )


@registry_app.command("verify")
def registry_verify(
    name: str = typer.Argument(..., help="Dataset name to verify."),
    version: Optional[str] = typer.Option(None, "--version", "-v"),
    output_dir: Path = typer.Option(Path("eval-results"), "--output-dir", "-o"),
) -> None:
    """Verify a dataset file against its registered hash."""
    from harness.core.dataset_registry import DatasetRegistry

    registry = DatasetRegistry(output_dir)
    entry = registry.get(name, version)
    if entry is None:
        console.print(f"[red]Dataset '{name}' not found in registry[/red]")
        raise typer.Exit(1)

    ok = registry.verify(entry)
    if ok:
        console.print(f"[green]✓ Integrity OK: '{entry.name}' v{entry.version}[/green]")
    else:
        console.print(f"[red]✗ Integrity FAILED: '{entry.name}' v{entry.version} has been modified[/red]")
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# audit — view audit log
# ---------------------------------------------------------------------------

audit_app = typer.Typer(name="audit", help="Inspect the eval audit log.")
app.add_typer(audit_app)


@audit_app.command("tail")
def audit_tail(
    n: int = typer.Option(20, "--lines", "-n", help="Number of recent records to show."),
    output_dir: Path = typer.Option(Path("eval-results"), "--output-dir", "-o"),
) -> None:
    """Show the most recent audit log records."""
    from harness.core.audit import AuditLogger

    audit = AuditLogger(output_dir)
    records = audit.tail(n)
    if not records:
        console.print("[yellow]No audit records found.[/yellow]")
        return
    for rec in records:
        status = rec.get("status", "?")
        color = "green" if status == "completed" else "red"
        console.print(
            f"  [{color}]{rec.get('logged_at', '?')[:19]}[/{color}]"
            f"  [{rec.get('run_id', '?')[:8]}]"
            f"  {rec.get('event', '?')}"
            f"  pass_rate={rec.get('pass_rate', 0):.1%}"
            f"  env={rec.get('environment', '?')}"
            f"  by={rec.get('operator', '?')}"
        )


if __name__ == "__main__":
    app()
