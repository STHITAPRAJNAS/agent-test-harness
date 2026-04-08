"""
HTML dashboard reporter.

Generates a self-contained HTML file with:
  - Summary statistics
  - Per-metric bar charts (rendered via inline Chart.js from CDN)
  - Per-case pass/fail table with expandable detail rows
  - Non-determinism variance indicators (when num_runs > 1)
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING

from harness.reporters.base import BaseReporter

if TYPE_CHECKING:
    from harness.core.models import HarnessReport

_HTML_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Agent Eval Report — {run_id}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; padding: 20px; background: #f5f5f5; color: #333; }}
  .card {{ background: #fff; border-radius: 8px; padding: 20px; margin-bottom: 16px; box-shadow: 0 1px 3px rgba(0,0,0,.1); }}
  h1 {{ font-size: 1.5rem; color: #1a1a2e; }}
  h2 {{ font-size: 1.1rem; border-bottom: 1px solid #eee; padding-bottom: 8px; }}
  .stats {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 12px; }}
  .stat {{ text-align: center; padding: 16px; border-radius: 6px; background: #f0f4ff; }}
  .stat-value {{ font-size: 2rem; font-weight: 700; }}
  .stat-label {{ font-size: 0.8rem; color: #666; margin-top: 4px; }}
  .pass {{ color: #16a34a; }} .fail {{ color: #dc2626; }} .warn {{ color: #d97706; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th {{ text-align: left; padding: 8px 12px; background: #f8f9fa; border-bottom: 2px solid #dee2e6; }}
  td {{ padding: 8px 12px; border-bottom: 1px solid #f0f0f0; }}
  tr:hover {{ background: #fafafa; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.75rem; font-weight: 600; }}
  .badge-pass {{ background: #dcfce7; color: #166534; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; }}
  details summary {{ cursor: pointer; color: #4f46e5; }}
  pre {{ background: #1e1e2e; color: #cdd6f4; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 0.8rem; }}
  .chart-container {{ max-width: 600px; }}
  .meta {{ font-size: 0.78rem; color: #888; }}
</style>
</head>
<body>
<div class="card">
  <h1>Agent Evaluation Report</h1>
  <p class="meta">Run ID: {run_id} &nbsp;|&nbsp; Generated: {generated_at} &nbsp;|&nbsp; Dataset: {dataset_id}</p>
  <div class="stats">
    <div class="stat"><div class="stat-value">{total_cases}</div><div class="stat-label">Total Cases</div></div>
    <div class="stat"><div class="stat-value pass">{passed_cases}</div><div class="stat-label">Passed</div></div>
    <div class="stat"><div class="stat-value fail">{failed_cases}</div><div class="stat-label">Failed</div></div>
    <div class="stat"><div class="stat-value {pass_rate_class}">{pass_rate}%</div><div class="stat-label">Pass Rate</div></div>
    <div class="stat"><div class="stat-value">{avg_score}</div><div class="stat-label">Avg Score</div></div>
    <div class="stat"><div class="stat-value">{avg_latency}</div><div class="stat-label">Avg Latency</div></div>
  </div>
</div>

<div class="card">
  <h2>Per-Metric Scores</h2>
  <div class="chart-container"><canvas id="metricsChart"></canvas></div>
</div>

<div class="card">
  <h2>Test Cases</h2>
  <table>
    <thead>
      <tr><th>Case ID</th><th>Name</th><th>Score</th><th>Latency</th><th>Status</th><th>Details</th></tr>
    </thead>
    <tbody>
      {case_rows}
    </tbody>
  </table>
</div>

<script>
const metricsData = {metrics_json};
new Chart(document.getElementById('metricsChart'), {{
  type: 'bar',
  data: {{
    labels: Object.keys(metricsData),
    datasets: [{{
      label: 'Score',
      data: Object.values(metricsData),
      backgroundColor: Object.values(metricsData).map(v => v >= 0.8 ? '#16a34a' : v >= 0.5 ? '#d97706' : '#dc2626'),
    }}]
  }},
  options: {{
    indexAxis: 'y',
    scales: {{ x: {{ min: 0, max: 1 }} }},
    plugins: {{ legend: {{ display: false }} }},
  }}
}});
</script>
</body>
</html>
"""

_CASE_ROW_TEMPLATE = """\
<tr>
  <td><code>{eval_id}</code></td>
  <td>{name}</td>
  <td>{score}</td>
  <td>{latency}</td>
  <td><span class="badge badge-{status_lower}">{status}</span></td>
  <td>
    <details>
      <summary>View</summary>
      <pre>{detail}</pre>
    </details>
  </td>
</tr>"""


class HtmlReporter(BaseReporter):
    async def write(self, report: "HarnessReport") -> None:
        out_dir = self.config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        run = report.eval_run
        metric_scores = run.per_metric_scores()

        case_rows = []
        for result in run.results:
            detail_lines = []
            for tr in result.turn_results:
                for ms in tr.metric_scores:
                    flag = "✓" if ms.passed else "✗"
                    detail_lines.append(
                        f"{flag} {ms.name}: {ms.value:.3f} (threshold={ms.threshold:.3f})"
                    )
                    if ms.reasoning:
                        detail_lines.append(f"   {ms.reasoning}")
            for err in result.errors:
                detail_lines.append(f"ERROR: {err}")

            score_class = "pass" if result.overall_score >= 0.8 else "warn" if result.overall_score >= 0.5 else "fail"
            case_rows.append(
                _CASE_ROW_TEMPLATE.format(
                    eval_id=result.eval_case_id[:30],
                    name=result.eval_case_name or "",
                    score=f'<span class="{score_class}">{result.overall_score:.3f}</span>',
                    latency=f"{result.latency_ms:.0f}ms" if result.latency_ms else "-",
                    status="PASS" if result.passed else "FAIL",
                    status_lower="pass" if result.passed else "fail",
                    detail="\n".join(detail_lines) or "No details",
                )
            )

        pass_rate_pct = run.pass_rate * 100
        html = _HTML_TEMPLATE.format(
            run_id=run.run_id,
            generated_at=report.generated_at.strftime("%Y-%m-%d %H:%M UTC"),
            dataset_id=run.dataset_id,
            total_cases=run.total_cases,
            passed_cases=run.passed_cases,
            failed_cases=run.failed_cases,
            pass_rate=f"{pass_rate_pct:.1f}",
            pass_rate_class="pass" if pass_rate_pct == 100 else "warn" if pass_rate_pct >= 50 else "fail",
            avg_score=f"{run.avg_score:.3f}",
            avg_latency=f"{run.avg_latency_ms:.0f}ms" if run.avg_latency_ms else "-",
            case_rows="\n".join(case_rows),
            metrics_json=json.dumps({k: round(v, 3) for k, v in metric_scores.items()}),
        )

        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
        path = out_dir / f"eval-report-{timestamp}.html"
        path.write_text(html, encoding="utf-8")

        latest = out_dir / "eval-report-latest.html"
        latest.write_text(html, encoding="utf-8")
