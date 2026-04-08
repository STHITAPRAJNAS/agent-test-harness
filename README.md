# Agent Test Harness

Enterprise-grade evaluation framework for AI agent applications, with **first-class Google ADK support**.

## Why This Exists

Testing AI agents is fundamentally different from testing traditional software:

| Challenge | Traditional Tests | Agent Tests |
|---|---|---|
| Outputs | Deterministic | Non-deterministic |
| Logic | Code paths | Reasoning + tool selection |
| Evaluation | Exact match | Semantic similarity + LLM judge |
| State | Stateless | Multi-turn session |
| Tooling | Unit → integration | Trajectory + response quality |

This harness addresses all of these with a layered evaluation strategy:

```
Layer 1 — Deterministic (fast, cheap, always on)
  ├── Tool Trajectory    → Did the agent call the right tools in order?
  └── Response Similarity → ROUGE-1/2/L or semantic cosine similarity

Layer 2 — LLM-judged (slower, flexible, for quality gates)
  ├── Response Quality   → Correctness, completeness, relevance
  ├── Tool Use Quality   → Appropriateness and efficiency of tool calls
  ├── Hallucination      → Groundedness against tool results/context
  ├── Safety             → Harmlessness compliance
  └── Task Success       → Multi-turn goal achievement

Layer 3 — Custom (bring your own evaluator)
  └── BaseEvaluator subclass → any domain-specific metric
```

## Architecture

```
agent-test-harness/
├── harness/
│   ├── core/
│   │   ├── models.py        ← All data models (EvalCase, EvalResult, …)
│   │   ├── config.py        ← Pydantic settings (YAML + env vars)
│   │   └── runner.py        ← Orchestrates execution + evaluation
│   ├── evaluators/
│   │   ├── trajectory.py    ← Tool call sequence verification
│   │   ├── response.py      ← ROUGE / semantic similarity
│   │   └── llm_judge.py     ← LLM-as-judge (quality, safety, hallucination)
│   ├── mocks/
│   │   ├── tool_mock.py     ← MockToolRegistry — fake tools for CI
│   │   ├── llm_mock.py      ← MockLLMBackend — deterministic offline testing
│   │   └── a2a_server.py    ← In-process mock A2A HTTP server
│   ├── loaders/
│   │   └── dataset.py       ← Load .test.json, .yaml, .jsonl, .csv
│   ├── reporters/
│   │   ├── console.py       ← Rich terminal output
│   │   ├── json_reporter.py
│   │   ├── html_reporter.py ← Self-contained dashboard with Chart.js
│   │   └── junit_reporter.py ← JUnit XML for CI/CD
│   ├── integrations/
│   │   ├── adk.py           ← Google ADK adapter
│   │   ├── a2a.py           ← A2A protocol adapter (remote agents)
│   │   ├── otel.py          ← OpenTelemetry integration
│   │   └── http.py          ← Generic HTTP agent adapter
│   └── cli/
│       └── main.py          ← `agent-eval` CLI (run, ping, validate, convert…)
├── examples/
│   ├── weather_agent/       ← Complete ADK example + eval suite
│   ├── multi_agent/         ← Multi-agent orchestration example
│   └── a2a_remote/          ← Remote A2A agent eval suite
├── tests/
│   └── unit/               ← Harness self-tests
├── .github/workflows/      ← CI/CD pipeline
├── docker/                 ← Containerised eval runner
└── harness.yaml            ← Root configuration
```

## Quick Start

### Install

```bash
pip install -e ".[adk]"      # with Google ADK support
pip install -e ".[all]"      # with all integrations
```

### Run evals from CLI

```bash
# Against a local ADK agent module
agent-eval run evals/ --agent my_package.agent

# Against a remote A2A agent endpoint
agent-eval run evals/ --a2a-url https://my-agent.example.com

# With API key authentication
agent-eval run evals/ --a2a-url https://my-agent.example.com --a2a-api-key $MY_KEY

# Discover a remote agent's capabilities
agent-eval ping https://my-agent.example.com

# With LLM judge enabled
agent-eval run evals/ --agent my_package.agent --llm-judge --judge-provider google

# Multiple runs for non-determinism analysis
agent-eval run evals/ --agent my_package.agent --num-runs 5

# Filter by tag
agent-eval run evals/ --agent my_package.agent --tags smoke,regression

# Scaffold a new project
agent-eval init ./my-agent-evals
```

### Run evals from Python

```python
import asyncio
from harness import HarnessRunner, EvalDataset
from harness.core.config import HarnessConfig

dataset = EvalDataset.from_file("evals/my_agent.test.json")
runner  = HarnessRunner.from_config("harness.yaml")
report  = asyncio.run(runner.run(dataset))
print(report.summary())
```

### Test a remote A2A agent

```python
import asyncio
from harness import HarnessRunner, EvalDataset

dataset = EvalDataset.from_file("evals/remote_agent.test.json")
runner  = HarnessRunner()
runner.set_a2a_agent(
    "https://my-agent.example.com",
    api_key="my-secret-key",
    prefer_streaming=True,   # use SSE if agent supports it
)
report = asyncio.run(runner.run(dataset))
print(report.summary())
```

### Test A2A agents offline with the mock server (CI/CD)

```python
import asyncio
import pytest
from harness.mocks.a2a_server import MockA2AServer
from harness import HarnessRunner, EvalDataset

@pytest.mark.asyncio
async def test_my_a2a_agent():
    async with MockA2AServer() as server:
        server.on_contains("hello", respond="Hi there!")
        server.on_contains(
            "weather",
            respond="It's sunny.",
            tool_calls=[{"name": "get_weather", "args": {"city": "London"}}],
        )

        runner = HarnessRunner()
        runner.set_a2a_agent(server.base_url)

        dataset = EvalDataset.from_file("evals/my_agent.test.json")
        report  = await runner.run(dataset)

        assert report.eval_run.pass_rate == 1.0
        server.calls[0].message_text  # inspect what was sent
```

### Attach a live ADK agent

```python
from google.adk.agents import LlmAgent
from harness import HarnessRunner, EvalDataset

agent = LlmAgent(name="my_agent", model="gemini-2.0-flash", tools=[my_tool])

dataset = EvalDataset.from_file("evals/my.test.json")
runner  = HarnessRunner()
runner.set_agent(agent)

report = asyncio.run(runner.run(dataset))
assert report.eval_run.pass_rate == 1.0
```

### Use mock tools in pytest (no real API calls)

```python
from harness.mocks.tool_mock import MockToolRegistry

registry = MockToolRegistry()
registry.add("get_weather", returns={"temperature": 15, "condition": "cloudy"})
registry.add("get_weather").on(args={"city": "Tokyo"}, returns={"temperature": 22})

# Verify calls after evaluation
registry["get_weather"].assert_called_with(city="London")
```

## Dataset Formats

### Google ADK `.test.json` (native, recommended)

```json
{
  "eval_set_id": "my_eval_set",
  "eval_cases": [{
    "eval_id": "case_001",
    "session_input": {"app_name": "my_agent", "user_id": "test", "state": {}},
    "conversation": [{
      "invocation_id": "inv_001",
      "user_content": {"role": "user", "parts": [{"text": "What is the weather in London?"}]},
      "final_response": {"role": "model", "parts": [{"text": "It's 15°C and cloudy."}]},
      "intermediate_data": {
        "tool_uses": [{"id": "t1", "name": "get_weather", "args": {"city": "London"}}],
        "intermediate_responses": []
      }
    }]
  }]
}
```

### YAML (human-friendly, supports rubrics)

```yaml
eval_set_id: my_evals
eval_cases:
  - eval_id: case_001
    user_input: "What is the weather in London?"
    expected_output: "It's 15°C and cloudy."
    expected_tools: [get_weather]
    tags: [smoke]
    rubric: "Should mention temperature in °C and weather condition."
```

### CSV (quick tabular format)

```csv
eval_id,user_input,expected_output,expected_tools,tags
case_001,What is the weather in London?,It's 15°C and cloudy.,get_weather,smoke
```

## Configuration

All settings are in `harness.yaml` and can be overridden with env vars:

```bash
HARNESS_RUNNER__NUM_RUNS=3           # 3 runs per case
HARNESS_EVALUATORS__SAFETY=true      # enable safety evaluator
HARNESS_JUDGE__PROVIDER=anthropic    # use Claude as judge
HARNESS_OTEL__ENABLED=true           # enable OpenTelemetry traces
```

## CI/CD Integration

The JUnit XML reporter integrates with every major CI platform:

```yaml
# GitHub Actions
- name: Run agent evals
  run: agent-eval run evals/ --agent my_module.agent --formats junit

- name: Publish results
  uses: EnricoMi/publish-unit-test-result-action@v2
  with:
    files: eval-results/junit-eval-latest.xml
```

## Adding Custom Evaluators

```python
from harness.evaluators.base import BaseEvaluator, MetricScore
from harness.core.models import EvalCase, ExpectedTurn, TurnOutput

class MyCustomEvaluator(BaseEvaluator):
    @property
    def name(self) -> str:
        return "my_custom_metric"

    async def evaluate_turn(self, turn_index, actual, expected, case):
        # Your logic here
        score = 1.0 if "python" in (actual.final_response.text or "").lower() else 0.0
        return [MetricScore(name=self.name, value=score, threshold=0.5)]

# Register:
runner = HarnessRunner(config)
runner.add_evaluator(MyCustomEvaluator())
```

List in `harness.yaml`:
```yaml
evaluators:
  custom:
    - mypackage.evals.MyCustomEvaluator
```

## Observability

The harness emits OpenTelemetry traces compatible with:
- **Arize Phoenix** — `HARNESS_OTEL__ENDPOINT=http://phoenix:6006/v1/traces`
- **Google Cloud Trace** — via OTLP exporter
- **Langfuse** — `HARNESS_OTEL__ENDPOINT=https://cloud.langfuse.com`
- **Jaeger** — `HARNESS_OTEL__ENDPOINT=http://jaeger:4317`

## Key Resources

- [Google ADK Documentation](https://google.github.io/adk-docs/)
- [ADK Evaluation Guide](https://google.github.io/adk-docs/evaluate/)
- [ADK GitHub](https://github.com/google/adk-python)
- [OpenTelemetry Python](https://opentelemetry.io/docs/instrumentation/python/)
- [Arize Phoenix](https://phoenix.arize.com/) — LLM observability
- [DeepEval](https://github.com/confident-ai/deepeval) — LLM testing framework
- [RAGAS](https://github.com/explodinggradients/ragas) — RAG/agent evaluation
