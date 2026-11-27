# Forge Spec: Single-App Multi-Agent Hub & Cross-Agent Evaluation Pipeline

## Overview

The `agent_examples` project contains multiple agent implementations (plain-python, langgraph-supervisor, and future openai-sdk / claude-sdk variants). Previously each agent was deployed as its own Databricks App. This spec consolidates everything into a **single Databricks App** that embeds all agent backends, serves a frontend with agent selector, and shares one MLflow experiment for tracing and evaluation.

This spec adds two new top-level modules:

1. **`shared-app/`** -- A single Python Databricks App that bundles all agent implementations behind a multi-agent router, serves a static frontend with agent selector and comparison mode, and uses MLflow AgentServer for the `/responses` endpoint.
2. **`eval/`** -- A cross-agent evaluation pipeline using `mlflow.genai.evaluate()` that runs the same eval dataset against every agent backend and produces comparable MLflow experiment results.

Together these enable rapid A/B comparison of agent architectures on identical tasks, using the existing 18-question eval dataset that spans six categories (simple_fact, quantitative_financial, financebench_adapted, sec_retrieval, multi_tool, equity_research).

## Architecture

### Single App with Multi-Agent Router

```
Browser  -->  shared-app (MLflow AgentServer, port 8000)
                  |
                  ├── /app/         Static frontend (agent selector + compare mode)
                  ├── /             MLflow chat proxy (basic test UI)
                  └── /responses    Multi-agent router
                        |
                        |  custom_inputs.agent_type
                        |
                  +-----+-----+
                  |           |
            PlainPython   LangGraph
             Agent        Supervisor
           (in-process)  (in-process)
```

- **Framework**: MLflow AgentServer (Python ASGI) with Starlette static file mount
- **Architecture**: Single process — all agent implementations imported and run in-process
- **Agent routing**: `@invoke` handler reads `custom_inputs.agent_type` from the request and delegates to the correct agent implementation
- **Frontend**: Static HTML/JS served at `/app/` with agent selector dropdown and side-by-side comparison mode
- **Tracing**: Router tags each MLflow trace with `agent_type` metadata automatically
- **No separate deployments**: One `app.yaml`, one `databricks.yml`, one Databricks App

### Why Single App?

| Aspect | Multi-App (old) | Single App (current) |
|--------|----------------|---------------------|
| Deployment | 3 apps (2 backends + 1 frontend) | 1 app |
| Communication | Network calls between apps | In-process function calls |
| Latency | Extra network hop per request | Direct invocation |
| Resource management | Separate service principals per app | One service principal, one resource set |
| Complexity | Frontend must know each backend URL | Router handles everything internally |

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
      |         +---> DatabricksOpenAI.responses.create()  (for deployed shared-app)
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

- **Scorers**: `Correctness()` (uses `expectations.expected_facts`), `Safety()`, `Guidelines()` (citation quality)
- **predict_fn contract**: Receives `question: str` as kwarg (unpacked from `inputs`), returns `str`
- **Data format**: TSV → `{"inputs": {"question": ...}, "expectations": {"expected_facts": [...], "expected_response": ...}}`
- **Async handling**: Plain-python agent's `run()` is async; predict_fn wraps with `asyncio.run()`
- **Deployed mode**: Calls `shared-app` via `DatabricksOpenAI` with `custom_inputs: {"agent_type": "plain_python"}`

### Technology Choices

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| App server | MLflow AgentServer (ASGI) | Native `/responses` endpoint, chat proxy, trace integration |
| Frontend | Static HTML/JS | No build step, no Node.js runtime needed, lightweight |
| Agent routing | `@invoke`/`@stream` with `custom_inputs` | Standard MLflow agent protocol, supports `DatabricksOpenAI` client |
| Evaluation | `mlflow.genai.evaluate()` | MLflow 3.x native, stores results in experiments |
| Scorers | `Correctness`, `Safety`, `Guidelines` | Built-in LLM judges, no custom scorer code needed |
| Package mgmt | uv | Project standard |
| Deployment | Databricks Apps + DABs | Single `databricks.yml` with all resources |

## Project Structure

```
shared-app/
├── app.yaml                        # uv run python -m agents.server
├── databricks.yml                  # All resources (UC, VS, Genie, LLM, experiment)
├── pyproject.toml                  # All dependencies for both agents
├── static/
│   └── index.html                  # Agent selector UI (single + compare mode)
├── agents/
│   ├── __init__.py
│   ├── server.py                   # MLflow AgentServer + static file mount
│   ├── router.py                   # @invoke/@stream → routes by agent_type
│   ├── plain_python/               # Plain Python agent (copied from plain-python-agent-app)
│   │   ├── agent.py, tools.py, utils.py, agent_config.yaml
│   └── langgraph/                  # LangGraph supervisor (copied from langgraph-supervisor-agent-app)
│       ├── agent.py, utils.py, self_query_retriever.py, agent_config.yaml

eval/
├── pyproject.toml
├── data_loader.py                  # TSV → MLflow format
├── agent_registry.py               # Agent configs (shared source of truth)
├── predict.py                      # predict_fn factories (deployed + local)
├── evaluate_agent.py               # Core eval with CLI
└── run_benchmarks.py               # Cross-agent comparison
```

## Features

See `forge-features.json` for the prioritized feature list organized into three phases:

- **Phase 1 (Core Setup)**: Project scaffolding, eval dataset loader, agent registry
- **Phase 2 (Evaluation Pipeline)**: predict_fn wrappers, scorer configuration, benchmark runner, results comparison
- **Phase 3 (Single App Frontend)**: Multi-agent router, static frontend with agent selector and comparison mode, MLflow trace tagging, Databricks App deployment

## Constraints

- Python 3.12 (pinned `>=3.12,<3.13` for dependency compatibility)
- uv for all package management, `prerelease = "allow"` for MLflow pre-releases
- `mlflow.genai.evaluate()` requires `predict_fn` to accept **unpacked kwargs** matching `inputs` keys
- `Correctness()` scorer needs `expectations.expected_facts` or `expectations.expected_response`
- Plain-python agent `PlainPythonAgent.run()` is async — predict_fn must use `asyncio.run()`
- `ResponsesAgentResponse` output items require an `id` field (UUID-based)
- `databricks-sdk[openai]` is required (not plain `databricks-sdk`)
- `httpx>=0.27,<1.0` pinned (httpx 1.x removed `AsyncClient`)
- `databricks-vectorsearch==0.40` pinned (langchain-databricks compatibility)
- `databricks.yml` resources must include all UC functions, vector search, Genie space, LLM endpoint, and MLflow experiment
- `app.yaml` must use `uv run python -m agents.server` (not entrypoint scripts, which have module resolution issues)

## Non-Goals

- **Building new agent backends**: The openai-sdk and claude-sdk backends are planned separately; this spec only builds the shared infrastructure to evaluate and compare them.
- **Custom scorer development**: We use only built-in MLflow scorers. Custom domain-specific scorers are out of scope.
- **Production deployment hardening**: No auth middleware, rate limiting, or multi-tenant isolation. This is a learning/demo tool.
- **Automated CI/CD**: No GitHub Actions or scheduled evaluation runs. Benchmarks are triggered manually.
- **Frontend state persistence**: No conversation history storage or user sessions across browser refreshes.
- **Full streaming**: Frontend uses non-streaming `/responses` calls for simplicity. MLflow chat proxy supports streaming for basic testing.
- **Next.js frontend**: Originally planned but replaced with static HTML/JS for single-app simplicity. The Next.js frontend in `shared-frontend/` remains as a reference but is not the primary deployment.
