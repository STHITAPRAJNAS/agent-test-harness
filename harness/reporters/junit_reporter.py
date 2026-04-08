"""
JUnit XML reporter for CI/CD integration.

Produces standard JUnit XML that is natively understood by:
  - GitHub Actions (test summary)
  - Jenkins, CircleCI, GitLab CI
  - Most CI/CD platforms
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime
from typing import TYPE_CHECKING

from harness.reporters.base import BaseReporter

if TYPE_CHECKING:
    from harness.core.models import EvalResult, HarnessReport


class JUnitReporter(BaseReporter):
    async def write(self, report: "HarnessReport") -> None:
        out_dir = self.config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        run = report.eval_run
        suite = ET.Element("testsuite")
        suite.set("name", f"agent-eval-{run.dataset_id}")
        suite.set("tests", str(run.total_cases))
        suite.set("failures", str(run.failed_cases))
        suite.set("errors", "0")
        suite.set("time", str(
            (run.avg_latency_ms or 0) * run.total_cases / 1000
        ))
        suite.set("timestamp", (run.started_at or datetime.utcnow()).isoformat())

        for result in run.results:
            tc = ET.SubElement(suite, "testcase")
            tc.set("name", result.eval_case_name or result.eval_case_id)
            tc.set("classname", f"eval.{run.dataset_id}")
            tc.set("time", str((result.latency_ms or 0) / 1000))

            if not result.passed:
                failure = ET.SubElement(tc, "failure")
                failure.set("type", "EvalFailure")
                failure_lines = []
                for tr in result.turn_results:
                    for ms in tr.metric_scores:
                        if not ms.passed:
                            failure_lines.append(
                                f"[turn {tr.turn_index}] {ms.name}: "
                                f"{ms.value:.3f} < threshold {ms.threshold:.3f}"
                            )
                            if ms.reasoning:
                                failure_lines.append(f"  Reasoning: {ms.reasoning}")
                for err in result.errors:
                    failure_lines.append(f"Error: {err}")
                failure.text = "\n".join(failure_lines)

            # Attach per-metric scores as system-out
            sys_out = ET.SubElement(tc, "system-out")
            lines = [f"Score: {result.overall_score:.3f}"]
            for tr in result.turn_results:
                for ms in tr.metric_scores:
                    lines.append(f"  {ms.name}: {ms.value:.3f} (threshold={ms.threshold:.3f})")
            sys_out.text = "\n".join(lines)

        tree = ET.ElementTree(suite)
        ET.indent(tree, space="  ")

        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
        path = out_dir / f"junit-eval-{timestamp}.xml"
        tree.write(str(path), encoding="utf-8", xml_declaration=True)

        latest = out_dir / "junit-eval-latest.xml"
        tree.write(str(latest), encoding="utf-8", xml_declaration=True)
