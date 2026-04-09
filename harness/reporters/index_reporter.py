"""
Report index writer.

After every run writes / updates an ``index.html`` in the output directory
that lists all previous reports as clickable links — gives a persistent
dashboard across runs without any server.

Also handles:
- ``open_browser`` — auto-opens the latest HTML report
- ``keep_reports`` — prunes old report sets
"""

from __future__ import annotations

import os
import re
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from harness.reporters.base import BaseReporter

if TYPE_CHECKING:
    from harness.core.models import HarnessReport


_INDEX_TEMPLATE = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Agent Eval — Report Index</title>
<style>
  body {{ font-family: system-ui, sans-serif; margin: 0; padding: 24px; background: #f5f7fb; }}
  h1 {{ color: #1a1a2e; font-size: 1.4rem; }}
  table {{ width: 100%; border-collapse: collapse; background: #fff;
           border-radius: 8px; box-shadow: 0 1px 4px rgba(0,0,0,.08); overflow: hidden; }}
  th {{ text-align: left; padding: 10px 14px; background: #f0f4ff;
        border-bottom: 2px solid #dde; font-size: .85rem; color: #444; }}
  td {{ padding: 10px 14px; border-bottom: 1px solid #f0f0f0; font-size: .88rem; }}
  tr:last-child td {{ border-bottom: none; }}
  a {{ color: #4f46e5; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .pass {{ color: #16a34a; font-weight: 600; }}
  .fail {{ color: #dc2626; font-weight: 600; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:12px; font-size:.75rem; font-weight:600; }}
  .badge-pass {{ background:#dcfce7; color:#166534; }}
  .badge-fail {{ background:#fee2e2; color:#991b1b; }}
  p.meta {{ font-size:.8rem; color:#888; }}
</style>
</head>
<body>
<h1>Agent Evaluation — Report Index</h1>
<p class="meta">Auto-generated · Updated {updated}</p>
<table>
  <thead>
    <tr>
      <th>Timestamp</th>
      <th>Dataset</th>
      <th>Cases</th>
      <th>Pass Rate</th>
      <th>Avg Score</th>
      <th>Environment</th>
      <th>Git SHA</th>
      <th>Reports</th>
    </tr>
  </thead>
  <tbody>
    {rows}
  </tbody>
</table>
</body>
</html>
"""

_ROW_TEMPLATE = """\
<tr>
  <td>{timestamp}</td>
  <td>{dataset_id}</td>
  <td>{total}</td>
  <td><span class="badge badge-{status_cls}">{pass_rate}</span></td>
  <td>{avg_score}</td>
  <td>{environment}</td>
  <td><code>{git_sha}</code></td>
  <td>{links}</td>
</tr>"""

_INDEX_DATA_FILE = ".index-data.json"


class IndexReporter(BaseReporter):
    """Maintains a persistent index.html in the output directory."""

    async def write(self, report: "HarnessReport") -> None:
        import json

        out_dir = self.config.output_dir
        data_file = out_dir / _INDEX_DATA_FILE

        # Load existing run history
        history: list[dict] = []
        if data_file.exists():
            try:
                history = json.loads(data_file.read_text())
            except Exception:
                history = []

        run = report.eval_run
        meta = run.metadata

        # Build links for this run
        links_html = _build_links(out_dir)

        entry = {
            "timestamp": report.generated_at.strftime("%Y-%m-%d %H:%M UTC"),
            "dataset_id": run.dataset_id,
            "total": run.total_cases,
            "pass_rate": f"{run.pass_rate:.1%}",
            "avg_score": f"{run.avg_score:.3f}",
            "environment": meta.get("environment", ""),
            "git_sha": meta.get("git_sha", ""),
            "status_cls": "pass" if run.pass_rate == 1.0 else "fail",
            "links_html": links_html,
        }
        # Prepend newest first
        history.insert(0, entry)

        # Prune old entries if keep_reports is set
        keep = self.config.keep_reports
        if keep > 0:
            history = history[:keep]

        data_file.write_text(json.dumps(history, indent=2))

        # Re-render index.html
        rows = "\n".join(
            _ROW_TEMPLATE.format(
                timestamp=e["timestamp"],
                dataset_id=e["dataset_id"],
                total=e["total"],
                pass_rate=e["pass_rate"],
                avg_score=e["avg_score"],
                environment=e["environment"],
                git_sha=e["git_sha"] or "—",
                status_cls=e["status_cls"],
                links=e["links_html"],
            )
            for e in history
        )

        html = _INDEX_TEMPLATE.format(
            updated=datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
            rows=rows or "<tr><td colspan='8'>No runs yet.</td></tr>",
        )
        index_path = out_dir / "index.html"
        index_path.write_text(html, encoding="utf-8")

        # Auto-open browser if configured
        if self.config.open_browser:
            latest_html = out_dir / "eval-report-latest.html"
            target = latest_html if latest_html.exists() else index_path
            try:
                webbrowser.open(target.resolve().as_uri())
            except Exception:
                pass


def _build_links(out_dir: Path) -> str:
    """Build HTML links for the most recent JSON/HTML/JUnit reports."""
    links = []
    for pattern, label in [
        ("eval-report-latest.html", "HTML"),
        ("eval-report-latest.json", "JSON"),
        ("junit-eval-latest.xml", "JUnit"),
    ]:
        p = out_dir / pattern
        if p.exists():
            links.append(f'<a href="{pattern}">{label}</a>')
    return " · ".join(links) if links else "—"
