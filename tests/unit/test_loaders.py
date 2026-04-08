"""Unit tests for dataset loaders."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from harness.loaders.dataset import DatasetLoader


@pytest.fixture
def tmp_dir(tmp_path: Path) -> Path:
    return tmp_path


class TestADKJsonLoader:
    def test_load_basic(self, tmp_dir: Path) -> None:
        data = {
            "eval_set_id": "test_set",
            "eval_cases": [
                {
                    "eval_id": "case_001",
                    "session_input": {"app_name": "my_agent", "user_id": "u1", "state": {}},
                    "conversation": [
                        {
                            "invocation_id": "inv_001",
                            "user_content": {"role": "user", "parts": [{"text": "Hello"}]},
                            "final_response": {"role": "model", "parts": [{"text": "Hi!"}]},
                            "intermediate_data": {
                                "tool_uses": [{"id": "t1", "name": "greet_tool", "args": {}}],
                                "intermediate_responses": [],
                            },
                        }
                    ],
                }
            ],
        }
        f = tmp_dir / "test.test.json"
        f.write_text(json.dumps(data), encoding="utf-8")

        ds = DatasetLoader.load(f)
        assert ds.eval_set_id == "test_set"
        assert len(ds) == 1
        case = ds.eval_cases[0]
        assert case.eval_id == "case_001"
        assert case.conversation[0].user_content.text == "Hello"
        assert case.conversation[0].final_response.text == "Hi!"
        assert case.conversation[0].tool_uses[0].name == "greet_tool"


class TestCSVLoader:
    def test_load_csv(self, tmp_dir: Path) -> None:
        csv_content = textwrap.dedent("""\
            eval_id,user_input,expected_output,expected_tools,tags
            c1,What is 2+2?,4,calculator,math
            c2,Hello world,,greet_tool,smoke
        """)
        f = tmp_dir / "test.csv"
        f.write_text(csv_content, encoding="utf-8")

        ds = DatasetLoader.load(f)
        assert len(ds) == 2
        assert ds.eval_cases[0].eval_id == "c1"
        assert ds.eval_cases[0].conversation[0].user_content.text == "What is 2+2?"
        assert ds.eval_cases[0].conversation[0].final_response.text == "4"
        assert ds.eval_cases[0].conversation[0].tool_uses[0].name == "calculator"
        assert "math" in ds.eval_cases[0].tags

    def test_missing_expected_output_ok(self, tmp_dir: Path) -> None:
        csv_content = "eval_id,user_input,expected_output\nc1,Hello,\n"
        f = tmp_dir / "test.csv"
        f.write_text(csv_content, encoding="utf-8")
        ds = DatasetLoader.load(f)
        assert ds.eval_cases[0].conversation[0].final_response is None


class TestJSONLLoader:
    def test_load_jsonl(self, tmp_dir: Path) -> None:
        lines = [
            json.dumps({"user_input": "Q1", "expected_output": "A1", "eval_id": "j1"}),
            json.dumps({"user_input": "Q2", "eval_id": "j2"}),
            "# this is a comment",
            "",
        ]
        f = tmp_dir / "test.jsonl"
        f.write_text("\n".join(lines), encoding="utf-8")
        ds = DatasetLoader.load(f)
        assert len(ds) == 2


class TestYAMLLoader:
    def test_load_yaml(self, tmp_dir: Path) -> None:
        yaml_content = textwrap.dedent("""\
            eval_set_id: yaml_test
            eval_cases:
              - eval_id: y1
                user_input: "What is Python?"
                expected_output: "A programming language."
                tags: [programming]
              - eval_id: y2
                user_input: "Hello"
                expected_tools: [greet]
        """)
        f = tmp_dir / "test.yaml"
        f.write_text(yaml_content, encoding="utf-8")
        ds = DatasetLoader.load(f)
        assert len(ds) == 2
        assert ds.eval_cases[0].eval_id == "y1"


class TestDirectoryLoader:
    def test_load_directory(self, tmp_dir: Path) -> None:
        evals_dir = tmp_dir / "evals"
        evals_dir.mkdir()

        # Write a .test.json
        data = {
            "eval_set_id": "s1",
            "eval_cases": [{"eval_id": "d1", "conversation": [{"user_content": {"role": "user", "parts": [{"text": "Q"}]}, "intermediate_data": {"tool_uses": [], "intermediate_responses": []}}]}],
        }
        (evals_dir / "set1.test.json").write_text(json.dumps(data), encoding="utf-8")

        # Write a CSV
        (evals_dir / "set2.csv").write_text(
            "eval_id,user_input\nd2,Hello\nd3,World\n", encoding="utf-8"
        )

        ds = DatasetLoader.load(evals_dir)
        assert len(ds) == 3  # 1 from json + 2 from csv
