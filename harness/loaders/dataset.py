"""
Dataset loader — reads eval cases from multiple file formats.

Supported formats:
* ``.test.json``  — Google ADK native format (primary target)
* ``.evalset.json`` — ADK eval set format
* ``.jsonl``      — one EvalCase JSON object per line
* ``.yaml`` / ``.yml`` — YAML list of eval cases
* ``.csv``        — simple tabular format (user_input, expected_output, [tags])
* Directory       — scans for all supported files recursively
"""

from __future__ import annotations

import csv
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import yaml

from harness.core.models import (
    ContentPart,
    EvalCase,
    EvalDataset,
    ExpectedTurn,
    ExpectedToolUse,
    Message,
    SessionInput,
)

logger = logging.getLogger(__name__)


class DatasetLoader:
    """Loads EvalDataset objects from various file formats."""

    @classmethod
    def load(cls, path: str | Path) -> EvalDataset:
        """Auto-detect format and load from file or directory."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Dataset path not found: {p}")

        if p.is_dir():
            return cls._load_directory(p)

        suffix = "".join(p.suffixes).lower()
        name = p.name.lower()

        if name.endswith(".test.json") or name.endswith(".evalset.json"):
            return cls._load_adk_json(p)
        elif suffix == ".jsonl":
            return cls._load_jsonl(p)
        elif suffix in (".yaml", ".yml"):
            return cls._load_yaml(p)
        elif suffix == ".json":
            return cls._load_json(p)
        elif suffix == ".csv":
            return cls._load_csv(p)
        else:
            raise ValueError(f"Unsupported dataset format: {p.suffix}")

    # ------------------------------------------------------------------
    # Google ADK .test.json / .evalset.json
    # ------------------------------------------------------------------

    @classmethod
    def _load_adk_json(cls, path: Path) -> EvalDataset:
        """
        Load Google ADK native .test.json format.

        ADK schema::

            {
              "eval_set_id": "...",
              "eval_cases": [
                {
                  "eval_id": "...",
                  "session_input": {"app_name": "...", "user_id": "...", "state": {}},
                  "conversation": [
                    {
                      "invocation_id": "...",
                      "user_content": {"role": "user", "parts": [{"text": "..."}]},
                      "final_response": {"role": "model", "parts": [{"text": "..."}]},
                      "intermediate_data": {
                        "tool_uses": [{"id": "...", "name": "...", "args": {...}}],
                        "intermediate_responses": []
                      }
                    }
                  ]
                }
              ]
            }
        """
        raw = json.loads(path.read_text(encoding="utf-8"))
        eval_cases = []

        for case_raw in raw.get("eval_cases", []):
            conversation = []
            for turn_raw in case_raw.get("conversation", []):
                user_msg = cls._parse_adk_message(turn_raw.get("user_content", {}))
                final_msg = cls._parse_adk_message(turn_raw.get("final_response")) if turn_raw.get("final_response") else None
                intermediate = turn_raw.get("intermediate_data", {})
                tool_uses = [
                    ExpectedToolUse(
                        name=tu["name"],
                        args=tu.get("args"),
                        match_mode="subset" if tu.get("args") else "name_only",
                    )
                    for tu in intermediate.get("tool_uses", [])
                ]
                conversation.append(
                    ExpectedTurn(
                        invocation_id=turn_raw.get("invocation_id"),
                        user_content=user_msg,
                        final_response=final_msg,
                        tool_uses=tool_uses,
                    )
                )

            session_raw = case_raw.get("session_input", {})
            session = SessionInput(
                app_name=session_raw.get("app_name", "agent"),
                user_id=session_raw.get("user_id", "test_user"),
                state=session_raw.get("state", {}),
            )

            eval_cases.append(
                EvalCase(
                    eval_id=case_raw.get("eval_id", str(uuid.uuid4())),
                    name=case_raw.get("name") or case_raw.get("eval_id"),
                    tags=case_raw.get("tags", []),
                    session_input=session,
                    conversation=conversation,
                    criteria_overrides=case_raw.get("criteria_overrides", {}),
                    metadata=case_raw.get("metadata", {}),
                )
            )

        return EvalDataset(
            eval_set_id=raw.get("eval_set_id", str(uuid.uuid4())),
            name=raw.get("name") or path.stem,
            eval_cases=eval_cases,
            default_criteria=raw.get("criteria", {}),
            metadata={"source_file": str(path)},
        )

    @classmethod
    def _parse_adk_message(cls, raw: dict[str, Any] | None) -> Message:
        if not raw:
            return Message(role="user", parts=[])
        role = raw.get("role", "user")
        # Normalise "assistant" → "model" for ADK compatibility
        if role == "assistant":
            role = "model"
        parts = [
            ContentPart(type="text", text=p.get("text", ""))
            for p in raw.get("parts", [])
            if p.get("text")
        ]
        return Message(role=role, parts=parts)  # type: ignore[arg-type]

    # ------------------------------------------------------------------
    # Generic JSON (harness-native format)
    # ------------------------------------------------------------------

    @classmethod
    def _load_json(cls, path: Path) -> EvalDataset:
        raw = json.loads(path.read_text(encoding="utf-8"))
        # Could be a single dataset or a list of cases
        if isinstance(raw, list):
            raw = {"eval_cases": raw}
        if "eval_cases" in raw or "eval_set_id" in raw:
            # Try ADK format first
            try:
                return cls._load_adk_json(path)
            except Exception:
                pass
        return EvalDataset.model_validate({**raw, "metadata": {"source_file": str(path)}})

    # ------------------------------------------------------------------
    # JSONL — one case per line
    # ------------------------------------------------------------------

    @classmethod
    def _load_jsonl(cls, path: Path) -> EvalDataset:
        cases = []
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                raw = json.loads(line)
                cases.append(cls._parse_simple_case(raw))
            except Exception as exc:
                logger.warning("Skipping malformed JSONL line %d in %s: %s", lineno, path, exc)
        return EvalDataset(
            name=path.stem,
            eval_cases=cases,
            metadata={"source_file": str(path)},
        )

    # ------------------------------------------------------------------
    # YAML
    # ------------------------------------------------------------------

    @classmethod
    def _load_yaml(cls, path: Path) -> EvalDataset:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if isinstance(raw, list):
            raw = {"eval_cases": raw}

        # Convert nested dicts to model format
        cases_raw = raw.get("eval_cases", [])
        cases = []
        for cr in cases_raw:
            try:
                cases.append(cls._parse_simple_case(cr))
            except Exception as exc:
                logger.warning("Skipping malformed case in %s: %s", path, exc)

        return EvalDataset(
            eval_set_id=raw.get("eval_set_id", str(uuid.uuid4())),
            name=raw.get("name", path.stem),
            eval_cases=cases,
            default_criteria=raw.get("criteria", {}),
            metadata={"source_file": str(path)},
        )

    # ------------------------------------------------------------------
    # CSV — simple tabular format
    # ------------------------------------------------------------------

    @classmethod
    def _load_csv(cls, path: Path) -> EvalDataset:
        """
        Expected CSV columns:
        * ``user_input``  (required) — the user message
        * ``expected_output`` (optional) — reference response
        * ``expected_tools`` (optional) — comma-separated tool names
        * ``tags`` (optional) — comma-separated tags
        * ``eval_id`` (optional)
        * ``rubric`` (optional) — rubric for LLM judge
        """
        cases = []
        with path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                user_text = row.get("user_input", "").strip()
                if not user_text:
                    continue

                expected_response = row.get("expected_output", "").strip() or None
                tools_raw = row.get("expected_tools", "").strip()
                tool_names = [t.strip() for t in tools_raw.split(",") if t.strip()] if tools_raw else []
                tags_raw = row.get("tags", "").strip()
                tags = [t.strip() for t in tags_raw.split(",") if t.strip()] if tags_raw else []
                rubric = row.get("rubric", "").strip() or None

                turn = ExpectedTurn(
                    user_content=Message.user(user_text),
                    final_response=Message.assistant(expected_response) if expected_response else None,
                    tool_uses=[ExpectedToolUse(name=t) for t in tool_names],
                    rubric=rubric,
                )
                cases.append(
                    EvalCase(
                        eval_id=row.get("eval_id", str(uuid.uuid4())),
                        tags=tags,
                        conversation=[turn],
                    )
                )

        return EvalDataset(
            name=path.stem,
            eval_cases=cases,
            metadata={"source_file": str(path)},
        )

    # ------------------------------------------------------------------
    # Directory — scan recursively
    # ------------------------------------------------------------------

    @classmethod
    def _load_directory(cls, directory: Path) -> EvalDataset:
        patterns = [
            "**/*.test.json",
            "**/*.evalset.json",
            "**/*.jsonl",
            "**/*.yaml",
            "**/*.yml",
            "**/*.csv",
        ]
        all_cases: list[EvalCase] = []
        found = set()
        for pattern in patterns:
            for p in sorted(directory.glob(pattern)):
                if p in found:
                    continue
                found.add(p)
                try:
                    dataset = cls.load(p)
                    all_cases.extend(dataset.eval_cases)
                    logger.info("Loaded %d cases from %s", len(dataset.eval_cases), p)
                except Exception as exc:
                    logger.warning("Failed to load %s: %s", p, exc)

        return EvalDataset(
            name=directory.name,
            eval_cases=all_cases,
            metadata={"source_dir": str(directory)},
        )

    # ------------------------------------------------------------------
    # Generic simple-case parser
    # ------------------------------------------------------------------

    @classmethod
    def _parse_simple_case(cls, raw: dict[str, Any]) -> EvalCase:
        """
        Parse a simplified case dict (harness-native or YAML format)::

            eval_id: case_001
            user_input: "What is the weather in London?"
            expected_output: "It is 15°C and cloudy."
            expected_tools: ["get_weather"]
            tags: [weather, smoke]
            rubric: "Should mention temperature and conditions."
        """
        # Simple shorthand format
        if "user_input" in raw:
            user_text = raw["user_input"]
            expected_text = raw.get("expected_output") or raw.get("expected_response")
            tools = raw.get("expected_tools", [])
            tool_uses = [
                ExpectedToolUse(name=t if isinstance(t, str) else t["name"])
                for t in tools
            ]
            turn = ExpectedTurn(
                user_content=Message.user(user_text),
                final_response=Message.assistant(expected_text) if expected_text else None,
                tool_uses=tool_uses,
                rubric=raw.get("rubric"),
            )
            return EvalCase(
                eval_id=raw.get("eval_id", str(uuid.uuid4())),
                name=raw.get("name"),
                tags=raw.get("tags", []),
                conversation=[turn],
                criteria_overrides=raw.get("criteria_overrides", {}),
                metadata=raw.get("metadata", {}),
            )

        # Full harness-native format (matches Pydantic model)
        return EvalCase.model_validate(raw)
