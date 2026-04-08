"""JSON report writer."""

from __future__ import annotations

import json
from datetime import datetime
from typing import TYPE_CHECKING

from harness.reporters.base import BaseReporter

if TYPE_CHECKING:
    from harness.core.models import HarnessReport


class JsonReporter(BaseReporter):
    async def write(self, report: "HarnessReport") -> None:
        out_dir = self.config.output_dir
        out_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
        path = out_dir / f"eval-report-{timestamp}.json"

        data = report.model_dump(mode="json")
        path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")

        # Also write a "latest" symlink for CI convenience
        latest = out_dir / "eval-report-latest.json"
        latest.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
