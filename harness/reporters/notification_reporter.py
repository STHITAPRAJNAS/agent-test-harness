"""
Notification reporter — alert on pass-rate drops via Slack, email, or webhook.

Triggered at the end of every eval run after the pass-rate threshold is
evaluated.  Alerts fire when ``report.eval_run.pass_rate < threshold``.

Supported channels
------------------
``slack``
    Posts to a Slack incoming-webhook URL (no Slack app install needed).
    Set ``HARNESS_NOTIFY__SLACK_WEBHOOK_URL`` or ``notifications.slack_webhook_url``.

``email``
    Sends via SMTP.  Configure host/port/credentials under ``notifications``.

``webhook``
    Generic HTTP POST (JSON payload) to any URL.

Usage in harness.yaml
---------------------
    notifications:
      enabled: true
      on_failure_only: true          # only alert when pass_rate < fail_threshold
      channels:
        - type: slack
          webhook_url: "secret://harness/slack_webhook"
        - type: webhook
          url: "https://hooks.example.com/agent-eval"
          headers:
            Authorization: "Bearer mytoken"
        - type: email
          smtp_host: "smtp.example.com"
          smtp_port: 587
          smtp_user: "ci@example.com"
          smtp_password: "secret://harness/smtp_password"
          from_addr: "ci@example.com"
          to_addrs: ["oncall@example.com"]
"""

from __future__ import annotations

import json
import logging
import smtplib
import ssl
from email.mime.text import MIMEText
from typing import Any
from urllib.request import Request, urlopen

from harness.core.models import HarnessReport
from harness.reporters.base import BaseReporter

logger = logging.getLogger(__name__)


class NotificationReporter(BaseReporter):
    """
    Emit Slack / email / generic webhook alerts after an eval run.

    Parameters
    ----------
    channels:
        List of channel configs (dicts with ``type`` key).
    on_failure_only:
        Only notify when the run fails (default True).
    fail_threshold:
        Pass-rate threshold below which a run is considered failed.
    """

    name = "notifications"

    def __init__(
        self,
        channels: list[dict[str, Any]],
        on_failure_only: bool = True,
        fail_threshold: float = 1.0,
    ) -> None:
        self.channels = channels
        self.on_failure_only = on_failure_only
        self.fail_threshold = fail_threshold

    async def write(self, report: HarnessReport) -> None:
        run = report.eval_run
        pass_rate = run.pass_rate
        failed = pass_rate < self.fail_threshold

        if self.on_failure_only and not failed:
            logger.debug("Notifications suppressed (run passed, on_failure_only=True)")
            return

        payload = self._build_payload(report, failed)

        for channel_cfg in self.channels:
            channel_type = channel_cfg.get("type", "webhook")
            try:
                if channel_type == "slack":
                    self._send_slack(channel_cfg, payload)
                elif channel_type == "email":
                    self._send_email(channel_cfg, report, failed)
                elif channel_type == "webhook":
                    self._send_webhook(channel_cfg, payload)
                else:
                    logger.warning("Unknown notification channel type: %s", channel_type)
            except Exception as exc:
                logger.error("Notification channel %s failed: %s", channel_type, exc)

    # ------------------------------------------------------------------
    # Payload builder
    # ------------------------------------------------------------------

    def _build_payload(self, report: HarnessReport, failed: bool) -> dict[str, Any]:
        run = report.eval_run
        status = "FAILED" if failed else "PASSED"
        return {
            "run_id": run.run_id,
            "status": status,
            "dataset_id": run.dataset_id,
            "pass_rate": run.pass_rate,
            "avg_score": run.avg_score,
            "total_cases": len(run.results),
            "passed_cases": sum(1 for r in run.results if r.passed),
            "failed_cases": sum(1 for r in run.results if not r.passed),
            "environment": run.metadata.get("environment", "unknown"),
            "git_sha": run.metadata.get("git_sha", ""),
            "started_at": run.started_at.isoformat() if run.started_at else "",
            "finished_at": run.finished_at.isoformat() if run.finished_at else "",
            "summary": report.summary(),
        }

    # ------------------------------------------------------------------
    # Slack
    # ------------------------------------------------------------------

    def _send_slack(self, cfg: dict[str, Any], payload: dict[str, Any]) -> None:
        url = cfg.get("webhook_url", "")
        if not url:
            import os
            url = os.environ.get("HARNESS_NOTIFY__SLACK_WEBHOOK_URL", "")
        if not url:
            raise ValueError("Slack webhook URL not configured")

        status = payload["status"]
        emoji = ":x:" if status == "FAILED" else ":white_check_mark:"
        color = "#CC0000" if status == "FAILED" else "#36A64F"

        slack_body = {
            "attachments": [
                {
                    "color": color,
                    "title": f"{emoji} Agent Eval {status}: {payload['dataset_id']}",
                    "fields": [
                        {"title": "Pass Rate", "value": f"{payload['pass_rate']:.1%}", "short": True},
                        {"title": "Avg Score", "value": f"{payload['avg_score']:.3f}", "short": True},
                        {"title": "Cases", "value": f"{payload['passed_cases']}/{payload['total_cases']}", "short": True},
                        {"title": "Environment", "value": payload["environment"], "short": True},
                        {"title": "Run ID", "value": payload["run_id"][:12], "short": True},
                        {"title": "Git SHA", "value": payload["git_sha"][:8] or "unknown", "short": True},
                    ],
                    "footer": "agent-test-harness",
                    "ts": "",
                }
            ]
        }

        self._http_post(url, slack_body)
        logger.info("Slack notification sent (status=%s)", status)

    # ------------------------------------------------------------------
    # Email
    # ------------------------------------------------------------------

    def _send_email(
        self, cfg: dict[str, Any], report: HarnessReport, failed: bool
    ) -> None:
        host = cfg.get("smtp_host", "localhost")
        port = int(cfg.get("smtp_port", 587))
        user = cfg.get("smtp_user", "")
        password = cfg.get("smtp_password", "")
        from_addr = cfg.get("from_addr", user)
        to_addrs: list[str] = cfg.get("to_addrs", [])

        if not to_addrs:
            raise ValueError("No email recipients configured in notifications channel")

        run = report.eval_run
        status = "FAILED" if failed else "PASSED"
        subject = f"[Agent Eval] {status} — {run.dataset_id} (pass_rate={run.pass_rate:.1%})"
        body = report.summary()

        msg = MIMEText(body, "plain")
        msg["Subject"] = subject
        msg["From"] = from_addr
        msg["To"] = ", ".join(to_addrs)

        context = ssl.create_default_context()
        with smtplib.SMTP(host, port) as smtp:
            smtp.ehlo()
            if port == 587:
                smtp.starttls(context=context)
            if user and password:
                smtp.login(user, password)
            smtp.sendmail(from_addr, to_addrs, msg.as_string())

        logger.info("Email notification sent to %s (status=%s)", to_addrs, status)

    # ------------------------------------------------------------------
    # Generic webhook
    # ------------------------------------------------------------------

    def _send_webhook(self, cfg: dict[str, Any], payload: dict[str, Any]) -> None:
        url = cfg.get("url", "")
        if not url:
            raise ValueError("Webhook URL not configured")
        headers = cfg.get("headers", {})
        self._http_post(url, payload, extra_headers=headers)
        logger.info("Webhook notification sent to %s", url)

    # ------------------------------------------------------------------
    # HTTP helper
    # ------------------------------------------------------------------

    @staticmethod
    def _http_post(
        url: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        body = json.dumps(payload).encode()
        headers = {"Content-Type": "application/json"}
        if extra_headers:
            headers.update(extra_headers)
        req = Request(url, data=body, headers=headers, method="POST")
        with urlopen(req, timeout=10) as resp:
            if resp.status not in (200, 201, 202, 204):
                raise RuntimeError(f"HTTP {resp.status} from {url}")
