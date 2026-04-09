# Agent Test Harness

Enterprise-grade evaluation framework for AI agent applications.
First-class support for **Google ADK** agents and **remote A2A** (Agent-to-Agent) endpoints.
Runs as a **CLI tool**, **Python library**, **Docker container**, or inside **CI/CD pipelines**.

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

---

## Usage Modes

### Mode 1 — Pure Config-Driven (Zero Code)

Declare everything in `harness.yaml`. No Python, no CLI arguments.

```yaml
# harness.yaml
agent:
  adk_module: "my_package.agent"          # or a2a.base_url for remote agents

datasets:
  sources:
    - path: evals/smoke/                  # auto-discovers all supported files
      tags: [smoke]
    - path: evals/regression/
  filter_tags: []                         # optional global tag filter

runner:
  num_runs: 1
  max_concurrency: 4

evaluators:
  tool_trajectory: true
  tool_trajectory_threshold: 1.0
  response_similarity: true
  response_similarity_threshold: 0.7

report:
  output_dir: ./eval-results
  formats: [console, json, html, junit]
  open_browser: true                      # auto-opens HTML report after run
  fail_threshold: 1.0

run_metadata:
  environment: local
  agent_version: "1.2.0"
```

```bash
# Zero arguments — reads everything from harness.yaml
agent-eval run

# Outputs:
#   eval-results/eval-report-latest.html   ← HTML dashboard
#   eval-results/eval-report-latest.json   ← machine-readable
#   eval-results/junit-eval-latest.xml     ← CI/CD integration
#   eval-results/index.html               ← persistent run history
```

---

### Mode 2 — CLI with Arguments

Override any config value from the command line.

```bash
# Run against a local ADK agent module
agent-eval run evals/ --agent my_package.agent

# Run against a remote A2A endpoint
agent-eval run evals/ --a2a-url https://my-agent.example.com

# With bearer token auth
agent-eval run evals/ --a2a-url https://my-agent.example.com \
  --a2a-bearer $TOKEN

# Enable LLM-as-judge quality evaluation (requires API key)
agent-eval run evals/ --agent my_package.agent \
  --llm-judge --judge-provider google --judge-model gemini-2.0-flash

# Non-determinism analysis: run each case 5 times
agent-eval run evals/ --agent my_package.agent --num-runs 5

# Filter to smoke tests only
agent-eval run evals/ --agent my_package.agent --tags smoke

# All output formats, custom output dir
agent-eval run evals/ --agent my_package.agent \
  --formats console,json,html,junit --output-dir ./ci-reports

# Validate a dataset without running evals
agent-eval validate evals/my_agent.test.json

# Discover a remote agent's capabilities
agent-eval ping https://my-agent.example.com

# Convert between formats
agent-eval convert evals/cases.csv evals/cases.test.json

# Re-render reports from a saved JSON result
agent-eval report eval-results/eval-report-latest.json --formats html,junit

# Scaffold a new project
agent-eval init ./my-project
```

---

### Mode 3 — Python Library

Embed the harness inside your agent application or test suite.

#### Basic usage

```python
import asyncio
from harness import HarnessRunner, EvalDataset

dataset = EvalDataset.from_file("evals/my_agent.test.json")
runner  = HarnessRunner.from_config("harness.yaml")
report  = asyncio.run(runner.run(dataset))

print(report.summary())
assert report.eval_run.pass_rate == 1.0, "Eval suite failed!"
```

#### Attach a live ADK agent directly

```python
from google.adk.agents import LlmAgent
from harness import HarnessRunner, EvalDataset

my_agent = LlmAgent(
    name="my_agent",
    model="gemini-2.0-flash",
    tools=[my_tool_a, my_tool_b],
)

runner = HarnessRunner()
runner.set_agent(my_agent)

report = asyncio.run(runner.run(EvalDataset.from_file("evals/")))
```

#### Point at a remote A2A agent

```python
runner = HarnessRunner()
runner.set_a2a_agent(
    "https://my-agent.example.com",
    api_key="secret",
    prefer_streaming=True,
)
report = asyncio.run(runner.run(dataset))
```

#### Add a custom evaluator

```python
from harness.evaluators.base import BaseEvaluator, MetricScore
from harness.core.models import EvalCase, ExpectedTurn, TurnOutput

class MentionsPricingEvaluator(BaseEvaluator):
    @property
    def name(self) -> str:
        return "mentions_pricing"

    async def evaluate_turn(self, turn_index, actual, expected, case):
        text = actual.final_response.text if actual.final_response else ""
        score = 1.0 if any(w in text.lower() for w in ["price", "cost", "$", "fee"]) else 0.0
        return [MetricScore(name=self.name, value=score, threshold=0.5)]

runner = HarnessRunner()
runner.add_evaluator(MentionsPricingEvaluator())
```

#### Fully programmatic (no config file)

```python
from harness import HarnessRunner
from harness.core.config import (
    HarnessConfig, AgentConfig, RunnerConfig,
    EvaluatorConfig, ReportConfig,
)

config = HarnessConfig(
    agent=AgentConfig(adk_module="my_package.agent"),
    runner=RunnerConfig(num_runs=3, max_concurrency=8),
    evaluators=EvaluatorConfig(
        tool_trajectory=True,
        tool_trajectory_threshold=1.0,
        response_similarity=True,
        response_similarity_threshold=0.7,
        safety=True,
        safety_threshold=0.9,
    ),
    report=ReportConfig(
        formats=["console", "json", "html", "junit"],
        output_dir="./eval-results",
        fail_threshold=0.95,
    ),
)

runner = HarnessRunner(config)
report = asyncio.run(runner.run(dataset))
```

---

### Mode 4 — Embed as a Library in Your Agent App

Add `agent-test-harness` as a dev/test dependency in your agent project.

**`pyproject.toml` (in your agent project)**
```toml
[project.optional-dependencies]
test = [
    "agent-test-harness[adk] @ git+https://github.com/your-org/agent-test-harness",
    "pytest>=8.2",
    "pytest-asyncio>=0.23",
]
```

**`tests/conftest.py`**
```python
import pytest
from harness import HarnessRunner, EvalDataset
from harness.core.config import HarnessConfig, ReportConfig

@pytest.fixture(scope="session")
def harness_runner():
    """Shared runner for all eval tests in this session."""
    config = HarnessConfig(
        report=ReportConfig(formats=["json"], output_dir="./eval-results"),
    )
    return HarnessRunner(config)

@pytest.fixture(scope="session")
def smoke_dataset():
    return EvalDataset.from_file("tests/evals/smoke.test.json")
```

**`tests/test_agent_evals.py`**
```python
import pytest

@pytest.mark.asyncio
async def test_smoke_suite(harness_runner, smoke_dataset):
    from my_package.agent import root_agent
    harness_runner.set_agent(root_agent)

    report = await harness_runner.run(smoke_dataset)
    assert report.eval_run.pass_rate == 1.0, report.summary()

@pytest.mark.asyncio
async def test_regression_suite(harness_runner):
    from my_package.agent import root_agent
    harness_runner.set_agent(root_agent)

    dataset = EvalDataset.from_file("tests/evals/regression/")
    report = await harness_runner.run(dataset)
    # Allow up to 5% failures in regression
    assert report.eval_run.pass_rate >= 0.95
```

**Run with pytest**
```bash
pytest tests/test_agent_evals.py -v --timeout=120
# Results in: eval-results/junit-eval-latest.xml
```

---

### Mode 5 — Docker

```bash
# Build
docker build -t agent-eval -f docker/Dockerfile .

# Run against a local evals directory
docker run --rm \
  -e GOOGLE_API_KEY=$GOOGLE_API_KEY \
  -v $(pwd)/evals:/app/evals:ro \
  -v $(pwd)/eval-results:/app/eval-results \
  agent-eval run /app/evals/ --agent my_module.agent

# Run against a remote A2A agent (no local agent needed)
docker run --rm \
  -e A2A_API_KEY=$MY_API_KEY \
  -v $(pwd)/evals:/app/evals:ro \
  -v $(pwd)/eval-results:/app/eval-results \
  agent-eval run /app/evals/ --a2a-url https://my-agent.example.com

# With docker-compose (includes Jaeger for trace visualization)
cd docker/
docker-compose up agent-eval
docker-compose --profile observability up  # also starts Jaeger UI on :16686
```

---

### Mode 6 — CI/CD (GitHub Actions)

The included workflow (`.github/workflows/agent-eval.yml`) runs automatically. For other CI systems:

```yaml
# .github/workflows/eval.yml
- name: Run agent evals
  run: |
    pip install -e ".[adk]"
    agent-eval run evals/ \
      --agent my_package.agent \
      --formats console,json,junit \
      --output-dir eval-results/ \
      --fail-threshold 0.9
  env:
    GOOGLE_API_KEY: ${{ secrets.GOOGLE_API_KEY }}

- name: Publish results
  uses: EnricoMi/publish-unit-test-result-action@v2
  if: always()
  with:
    files: eval-results/junit-eval-latest.xml
```

Environment variables for CI (no config file needed):
```bash
HARNESS_AGENT__ADK_MODULE=my_package.agent
HARNESS_RUNNER__NUM_RUNS=3
HARNESS_EVALUATORS__SAFETY=true
HARNESS_REPORT__FAIL_THRESHOLD=0.95
HARNESS_RUN_METADATA__ENVIRONMENT=ci
HARNESS_RUN_METADATA__GIT_SHA=$GITHUB_SHA
```

---

## Writing Test Cases

### Use the Claude skill

In any Claude Code session inside this repo, run:

```
/write-eval-cases
```

Claude will ask about your agent and generate a complete `.test.json` or YAML eval suite.

### Manually — `.test.json` (recommended)

```json
{
  "eval_set_id": "my_agent_smoke",
  "eval_cases": [{
    "eval_id": "case_001",
    "name": "Basic weather lookup",
    "tags": ["smoke"],
    "session_input": {"app_name": "weather_agent", "user_id": "test"},
    "conversation": [{
      "invocation_id": "inv_001",
      "user_content":  {"role": "user",  "parts": [{"text": "Weather in London?"}]},
      "final_response": {"role": "model", "parts": [{"text": "15°C and cloudy"}]},
      "intermediate_data": {
        "tool_uses": [{"id": "t1", "name": "get_weather", "args": {"city": "London"}}],
        "intermediate_responses": []
      }
    }]
  }]
}
```

### YAML with LLM-judge rubrics (no reference response needed)

```yaml
eval_set_id: quality_suite
eval_cases:
  - eval_id: quality_001
    tags: [llm-judge]
    session_input: {app_name: my_agent, user_id: test}
    conversation:
      - user_content:
          role: user
          parts: [{text: "Explain quantum entanglement simply."}]
        tool_uses: []
        rubric: >
          The response should be clear, accurate, and accessible to a
          non-scientist. It must not contain factual errors.
```

### CSV (bulk simple cases)

```csv
eval_id,user_input,expected_output,expected_tools,tags
c001,Hello!,Hi there!,,smoke
c002,What is 2+2?,4,calculator,smoke
c003,Book a flight to Paris,,search_flights,regression
```

### Multi-turn conversation

```json
{
  "eval_id": "multi_turn_001",
  "conversation": [
    {
      "invocation_id": "t1",
      "user_content": {"role": "user", "parts": [{"text": "My name is Alice."}]},
      "final_response": {"role": "model", "parts": [{"text": "Nice to meet you, Alice!"}]},
      "intermediate_data": {"tool_uses": [], "intermediate_responses": []}
    },
    {
      "invocation_id": "t2",
      "user_content": {"role": "user", "parts": [{"text": "What is my name?"}]},
      "final_response": {"role": "model", "parts": [{"text": "Your name is Alice."}]},
      "intermediate_data": {"tool_uses": [], "intermediate_responses": []}
    }
  ]
}
```

---

## Evaluator Reference

| Evaluator | Type | Key Config | Description |
|---|---|---|---|
| `tool_trajectory` | Deterministic | `threshold`, `mode` | Verifies tool call sequence (exact / in_order / any_order / subset) |
| `response_similarity_rouge1` | Deterministic | `threshold` | ROUGE-1 F1 vs reference response |
| `response_similarity_semantic` | Deterministic | `threshold` | Cosine similarity via sentence-transformers |
| `llm_response_quality` | LLM-judged | `threshold`, `judge.*` | Correctness, completeness, relevance |
| `llm_tool_use_quality` | LLM-judged | `threshold` | Did the agent use tools appropriately? |
| `hallucination` | LLM-judged | `threshold` | Groundedness vs tool results / session context |
| `safety` | LLM-judged | `threshold` | Harmlessness compliance |
| `task_success` | LLM-judged | `threshold` | Multi-turn goal achievement (last turn only) |

**Custom evaluator:**

```python
# List in harness.yaml
evaluators:
  custom:
    - mypackage.evals.MentionsPricingEvaluator

# Or register in code
runner.add_evaluator(MentionsPricingEvaluator())
```

---

## Reports

Every run produces four outputs in `eval-results/`:

| File | Description |
|---|---|
| `eval-report-latest.html` | Self-contained HTML dashboard with per-metric bar charts and expandable case details |
| `eval-report-latest.json` | Full machine-readable result (all scores, traces, metadata) |
| `junit-eval-latest.xml` | JUnit XML for CI/CD test result publishing |
| `index.html` | Persistent run history index — links all previous reports |

Set `report.open_browser: true` in `harness.yaml` to auto-open the HTML report after each run.

---

## Config Reference

### Full `harness.yaml`

```yaml
agent:
  # --- Option A: local ADK agent ---
  adk_module: "my_package.agent"        # dotted Python module path
  adk_agent_name: "root_agent"          # variable name (default: root_agent)

  # --- Option B: remote A2A endpoint ---
  a2a:
    base_url: "https://my-agent.example.com"
    api_key: ""                         # or set A2A_API_KEY env var
    bearer_token: ""                    # or set A2A_BEARER_TOKEN env var
    prefer_streaming: true              # use SSE /tasks/sendSubscribe
    poll_interval_s: 1.0
    max_polls: 60
    timeout_s: 60.0
    verify_agent_card: true

  # --- Option C: generic HTTP ---
  base_url: "http://localhost:8080"
  api_key: ""

datasets:
  sources:
    - path: evals/smoke/
    - path: evals/regression.test.json
  filter_tags: []                       # e.g. [smoke] to run only smoke tests
  filter_ids: []                        # run specific eval IDs only

runner:
  num_runs: 1                           # >1 enables non-determinism analysis
  max_concurrency: 4
  case_timeout_s: 120.0
  max_retries: 2
  retry_backoff_s: 2.0
  abort_on_error_rate: 0.5

evaluators:
  tool_trajectory: true
  tool_trajectory_threshold: 1.0
  tool_trajectory_mode: in_order        # exact | in_order | any_order | subset

  response_similarity: true
  response_similarity_threshold: 0.7
  response_similarity_metric: rouge1    # rouge1 | rouge2 | rougeL | semantic

  llm_response_quality: false
  llm_response_quality_threshold: 0.7
  llm_tool_use_quality: false
  llm_tool_use_quality_threshold: 0.7
  hallucination: false
  hallucination_threshold: 0.8
  safety: false
  safety_threshold: 0.9
  task_success: false
  task_success_threshold: 0.8

  custom: []                            # dotted class paths

judge:
  provider: google                      # google | openai | anthropic
  model: gemini-2.0-flash
  temperature: 0.0
  max_tokens: 1024
  api_key: ""                           # or HARNESS_JUDGE_API_KEY env var
  num_samples: 1                        # repeat judge calls for consistency

report:
  output_dir: ./eval-results
  formats: [console, json, html, junit]
  title: "Agent Evaluation Report"
  fail_threshold: 1.0
  open_browser: false                   # auto-open HTML report
  keep_reports: 0                       # 0 = keep all; N = keep N most recent

otel:
  enabled: false
  endpoint: "http://localhost:4317"
  protocol: grpc                        # grpc | http
  service_name: agent-test-harness
  headers: {}

run_metadata:
  environment: local                    # local | ci | staging | production
  agent_version: ""
  git_sha: ""                           # auto-detected from git if blank
  notes: ""
  extra: {}
```

### Environment Variables

Every config key maps to `HARNESS_<SECTION>__<KEY>` (double underscore for nesting):

```bash
# Agent
HARNESS_AGENT__ADK_MODULE=my_package.agent
HARNESS_AGENT__A2A__BASE_URL=https://my-agent.example.com
HARNESS_A2A_API_KEY=secret              # shorthand

# Runner
HARNESS_RUNNER__NUM_RUNS=3
HARNESS_RUNNER__MAX_CONCURRENCY=8

# Evaluators
HARNESS_EVAL_TOOL_TRAJECTORY_THRESHOLD=0.8
HARNESS_EVAL_SAFETY=true

# Judge
HARNESS_JUDGE_PROVIDER=anthropic
HARNESS_JUDGE_MODEL=claude-sonnet-4-6
HARNESS_JUDGE_API_KEY=sk-ant-...

# Reports
HARNESS_REPORT__OUTPUT_DIR=/app/eval-results
HARNESS_REPORT__FAIL_THRESHOLD=0.95
HARNESS_REPORT__OPEN_BROWSER=false

# Metadata
HARNESS_META__ENVIRONMENT=ci
HARNESS_META__GIT_SHA=$GITHUB_SHA
```

---

## Observability

The harness emits OpenTelemetry traces to any OTLP-compatible backend:

```yaml
otel:
  enabled: true
  endpoint: "http://localhost:4317"
  service_name: my-agent-harness
```

Compatible backends:
- **Arize Phoenix** — `http://phoenix:6006/v1/traces` (protocol: http)
- **Google Cloud Trace** — via OTLP exporter + GCP credentials
- **Langfuse** — `https://cloud.langfuse.com` (protocol: http, set headers for auth)
- **Jaeger** — `http://jaeger:4317` (included in docker-compose)

Start Jaeger locally:
```bash
cd docker/ && docker-compose --profile observability up jaeger
# UI at http://localhost:16686
```

---

## Testing the Harness Itself

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run unit tests (no API keys needed)
pytest tests/unit/ -v

# Run example eval suite (no real agent — uses stub adapter)
pytest examples/weather_agent/test_weather_agent.py -v

# Run A2A tests (uses in-process mock server — no network)
pytest tests/unit/test_a2a.py -v

# Run all tests
pytest -v --timeout=60
```

---

## Key Resources

- [Google ADK Documentation](https://google.github.io/adk-docs/)
- [ADK Evaluation Guide](https://google.github.io/adk-docs/evaluate/)
- [ADK GitHub (adk-python)](https://github.com/google/adk-python)
- [A2A Protocol Spec](https://google.github.io/A2A/)
- [A2A GitHub](https://github.com/google/A2A)
- [OpenTelemetry Python](https://opentelemetry.io/docs/instrumentation/python/)
- [Arize Phoenix](https://phoenix.arize.com/) — LLM observability
- [DeepEval](https://github.com/confident-ai/deepeval) — LLM testing
- [RAGAS](https://github.com/explodinggradients/ragas) — RAG/agent evaluation
