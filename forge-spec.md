# Forge Spec: Shared Frontend & Cross-Agent Evaluation Pipeline

## Overview

The `agent_examples` project contains multiple agent backends (plain-python, langgraph-supervisor, and future openai-sdk / claude-sdk variants) that all implement the same MLflow Responses API (`/responses` endpoint). Today, each backend either has its own bespoke frontend or none at all, and there is no systematic way to compare agent quality across implementations.

This spec adds two new top-level modules:

1. **`shared-frontend/`** -- A lightweight Gradio-based Databricks App that can talk to any deployed agent backend, with single-agent chat and side-by-side comparison modes.
2. **`eval/`** -- A cross-agent evaluation pipeline using `mlflow.genai.evaluate()` that runs the same eval dataset against every backend and produces comparable MLflow experiment results.

Together these enable rapid A/B comparison of agent architectures on identical tasks, using the existing 18-question eval dataset that spans six categories (simple_fact, quantitative_financial, financebench_adapted, sec_retrieval, multi_tool, equity_research).

## Architecture

### Shared Frontend

```
Browser  -->  Gradio App (port 8000)
                  |
                  |  DatabricksOpenAI.responses.create()
                  |
          +-------+-------+
          |               |
   Agent App A       Agent App B
   (deployed)        (deployed)
```

- **Framework**: Gradio (Python-only, no Node.js build step)
- **Deployment**: Standalone Databricks App via `databricks.yml`
- **Agent routing**: Dropdown selects the target agent app name; the frontend uses `DatabricksOpenAI` with `base_url` pointed at the selected app's serving URL
- **Comparison mode**: Sends the same user message to two selected agents in parallel, renders responses side-by-side
- **Tracing**: Each request is wrapped in an MLflow span that tags `agent_type` for later filtering

### Cross-Agent Evaluation Pipeline

```
eval_dataset.tsv
      |
      v
  eval/evaluate_agent.py
      |   (loads dataset, builds predict_fn per agent_type)
      |
      +---> mlflow.genai.evaluate(predict_fn=..., scorers=[...])
      |         |
      |         +---> DatabricksOpenAI.responses.create()  (for deployed agents)
      |         +---> direct import + asyncio.run()         (for local agents)
      |
      v
  MLflow Experiment (tagged by agent_type)

eval/run_benchmarks.py
      |
      +---> runs evaluate_agent.py for each available agent
      +---> collects & compares results across agents
      +---> prints summary table
```

- **Scorers**: `Correctness()`  (uses `expectations.expected_facts`), `Safety()`, `Guidelines()` (citation quality guidelines)
- **predict_fn contract**: Receives `question: str` as kwarg (unpacked from `inputs`), returns `str` (assistant response text)
- **Data format**: TSV converted to list of dicts with `{"inputs": {"question": ...}, "expectations": {"expected_facts": [...], "expected_response": ...}}`
- **Async handling**: Plain-python agent's `run()` is async; predict_fn wraps with `asyncio.run()`

### Technology Choices

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| Frontend framework | Gradio | Python-only, built-in chat component, minimal deps |
| Agent client | `DatabricksOpenAI` | Native Databricks auth, supports Responses API |
| Evaluation | `mlflow.genai.evaluate()` | MLflow 3.x native, stores results in experiments |
| Scorers | `Correctness`, `Safety`, `Guidelines` | Built-in LLM judges, no custom scorer code needed |
| Package mgmt | uv | Project standard |
| Deployment | Databricks Apps + DABs | Consistent with existing agent app deployments |

## Features

See `forge-features.json` for the prioritized feature list organized into three phases:

- **Phase 1 (Core Setup)**: Project scaffolding, eval dataset loader, agent client abstraction
- **Phase 2 (Evaluation Pipeline)**: predict_fn wrappers, scorer configuration, benchmark runner, results comparison
- **Phase 3 (Frontend App)**: Gradio chat UI, agent selector, comparison mode, MLflow trace tagging, Databricks App deployment

## Constraints

- Python 3.12+, uv for all package management
- `mlflow.genai.evaluate()` requires `predict_fn` to accept **unpacked kwargs** (not a dict) matching `inputs` keys
- `Correctness()` scorer needs `expectations.expected_facts` or `expectations.expected_response`
- Plain-python agent `PlainPythonAgent.run()` is async -- predict_fn must use `asyncio.run()`
- `DatabricksOpenAI.responses.create()` requires the agent app to be deployed and accessible
- For local testing, agents can be imported directly and invoked without deployment
- The frontend app must handle streaming responses gracefully (initial version can use non-streaming)
- All agent backends use Responses API format: input is list of message dicts, output has `.output_text`
- `databricks.yml` resources must include permissions for the MLflow experiment

## Non-Goals

- **Building new agent backends**: The openai-sdk and claude-sdk backends are planned separately; this spec only builds the shared infrastructure to evaluate and compare them.
- **Custom scorer development**: We use only built-in MLflow scorers (Correctness, Safety, Guidelines). Custom domain-specific scorers are out of scope.
- **Production deployment hardening**: No auth middleware, rate limiting, or multi-tenant isolation for the frontend. This is a learning/demo tool.
- **Automated CI/CD**: No GitHub Actions or scheduled evaluation runs. Benchmarks are triggered manually.
- **Frontend state persistence**: No conversation history storage or user sessions across browser refreshes.
- **Streaming in comparison mode**: Side-by-side mode uses non-streaming invocations for simplicity.
