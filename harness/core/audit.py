"""
Audit logger — SOC 2 / compliance-grade structured log of every EvalRun.

Each run appends a single JSONL record to ``audit.log`` in the output
directory.  Records are append-only (never modified).

Fields logged
-------------
``event``
    Always ``"eval_run_completed"`` for now; extensible.
``run_id``
    Unique run identifier (UUID).
``started_at``, ``finished_at``
    ISO-8601 timestamps.
``operator``
    Who/what triggered the run — from ``run_metadata.operator``.
``environment``
    ``local`` / ``ci`` / ``staging`` / ``production``.
``git_sha``
    Commit SHA at run time (auto-detected if blank).
``agent_version``
    Declared agent version string.
``dataset_id``
    Evaluated dataset identifier.
``total_cases``, ``passed_cases``, ``failed_cases``
    Case-level counts.
``pass_rate``, ``avg_score``
    Aggregate metrics.
``config_hash``
    SHA-256 of the serialised HarnessConfig (reproducibility).
``status``
    EvalRun.status enum value.

Usage
-----
The audit logger is activated automatically when ``audit.enabled: true`` is
set in harness.yaml.  It can also be used standalone::

    audit = AuditLogger(Path("eval-results/"), operator="ci-bot")
    await audit.log_run(report)
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from harness.core.models import HarnessReport

logger = logging.getLogger(__name__)

_AUDIT_FILE = "audit.log"


class AuditLogger:
    """
    Append-only structured audit log for eval runs.

    Parameters
    ----------
    output_dir:
        Directory where ``audit.log`` is written.
    operator:
        Identity of the triggering operator (human username, CI bot name,
        service account, etc.).  Defaults to the OS user.
    extra_fields:
        Additional key/value pairs to include in every audit record.
    """

    def __init__(
        self,
        output_dir: Path,
        operator: str = "",
        extra_fields: dict[str, Any] | None = None,
    ) -> None:
        self.output_dir = output_dir
        self.operator = operator or _detect_operator()
        self.extra_fields = extra_fields or {}

    @property
    def path(self) -> Path:
        return self.output_dir / _AUDIT_FILE

    async def log_run(self, report: "HarnessReport") -> None:
        """Append one audit record for the completed eval run."""
        run = report.eval_run
        config_hash = _hash_config(run.config_snapshot)

        record: dict[str, Any] = {
            "event": "eval_run_completed",
            "run_id": run.run_id,
            "started_at": run.started_at.isoformat() if run.started_at else None,
            "finished_at": run.finished_at.isoformat() if run.finished_at else None,
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "operator": self.operator,
            "environment": run.metadata.get("environment", "unknown"),
            "git_sha": run.metadata.get("git_sha", ""),
            "agent_version": run.metadata.get("agent_version", ""),
            "dataset_id": run.dataset_id,
            "status": str(run.status.value) if hasattr(run.status, "value") else str(run.status),
            "total_cases": len(run.results),
            "passed_cases": sum(1 for r in run.results if r.passed),
            "failed_cases": sum(1 for r in run.results if not r.passed),
            "pass_rate": run.pass_rate,
            "avg_score": run.avg_score,
            "config_hash": config_hash,
            **self.extra_fields,
        }

        await self._append(record)
        logger.debug("Audit record written: run_id=%s", run.run_id)

    async def log_event(self, event: str, **fields: Any) -> None:
        """Append an arbitrary audit event (e.g. baseline promotion)."""
        record: dict[str, Any] = {
            "event": event,
            "logged_at": datetime.now(timezone.utc).isoformat(),
            "operator": self.operator,
            **fields,
            **self.extra_fields,
        }
        await self._append(record)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    async def _append(self, record: dict[str, Any]) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, separators=(",", ":"), default=str) + "\n"
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line)

    def read_all(self) -> list[dict[str, Any]]:
        """Return all audit records as a list of dicts."""
        if not self.path.exists():
            return []
        records: list[dict[str, Any]] = []
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        logger.warning("Skipping malformed audit line: %s", line[:80])
        return records

    def tail(self, n: int = 20) -> list[dict[str, Any]]:
        """Return the last *n* audit records."""
        return self.read_all()[-n:]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _detect_operator() -> str:
    """Best-effort: return CI actor, git user, or OS user."""
    for env_var in ("GITHUB_ACTOR", "GITLAB_USER_LOGIN", "CI_USER", "USER", "USERNAME"):
        val = os.environ.get(env_var, "")
        if val:
            return val
    return "unknown"


def _hash_config(config_snapshot: dict[str, Any] | None) -> str:
    if not config_snapshot:
        return ""
    blob = json.dumps(config_snapshot, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
