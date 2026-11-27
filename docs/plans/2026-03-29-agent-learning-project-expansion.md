# Agent Learning Project Expansion — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expand the existing financial research agent project into a comprehensive learning platform covering 4 frameworks, 3 architectures, memory patterns, and evaluation — each as a standalone, production-deployable Databricks App.

**Architecture:** Each app is self-contained with its own `pyproject.toml`, `agent_server/`, and `databricks.yml`. All apps share the same Databricks tools (UC functions, vector search, Genie space) via shared configs. The `dev/` directory remains for prototyping. An `eval/` directory provides cross-app benchmarking.

**Tech Stack:** Python 3.12, uv, LangGraph, OpenAI Agents SDK, Claude Agent SDK (anthropic), Databricks (vector search, UC functions, Genie, Lakebase), MLflow 3, Pydantic

---

## Existing State

**What exists and works:**
- `configs/langgraph_agent_config.yaml` — all tool configs (UC functions, vector search, Genie, web search, prompts)
- `configs/openai_agent_config.yaml` — OpenAI SDK configs
- `dev/langgraph/multi_agent_supervisor.py` — supervisor pattern with 4 sub-agents
- `dev/langgraph/deep_research_agent.py` — plan-execute-synthesize-validate pattern
- `dev/openai_agent_sdk/rag_agent.py` — RAG agent with self-query search
- `dev/openai_agent_sdk/uc_function_agent.py` — UC function agent
- `langgraph-supervisor-agent-app/` — production app with React frontend
- `agent_infra/` — data pipelines (structured + unstructured)
- Databricks resources: `fins_genai.agents.*` tables, vector search index, Genie space, UC functions

**Shared Databricks resources all apps will use:**
- UC functions: `fins_genai.agents.search_company_information_by_stock_ticker`, `fins_genai.agents.search_company_information_by_sector_group`, `fins_genai.agents.search_web_tavily`
- Vector search: `fins_genai.agents.sec_docs_gold_content_vs_index` (endpoint: `one-env-shared-endpoint-10`)
- Genie space: `01f0e835975712dfb706d68f72a93622`
- LLM endpoints: `databricks-claude-sonnet-4`, `databricks-claude-sonnet-4-5`

---

## File Structure

```
agent_examples/
├── configs/                                    # EXISTING — shared configs
│   ├── langgraph_agent_config.yaml
│   └── openai_agent_config.yaml
├── dev/                                        # EXISTING — prototyping scratchpad
│   ├── langgraph/
│   └── openai_agent_sdk/
├── agent_infra/                                # EXISTING — data pipelines
├── data/                                       # EXISTING — sample data
│
├── langgraph-supervisor-agent-app/             # EXISTING — production app
│
│   ========== NEW APPS ==========
│
├── plain-python-agent-app/                     # Task 1-2: No framework
│   ├── agent_server/
│   │   ├── __init__.py
│   │   ├── agent.py                            # Tool-calling loop from scratch
│   │   ├── tools.py                            # Shared tool wrappers
│   │   ├── start_server.py                     # MLflow AgentServer
│   │   └── utils.py                            # Auth helpers
│   ├── tests/
│   │   ├── test_tools.py
│   │   └── test_agent.py
│   ├── pyproject.toml
│   ├── databricks.yml
│   ├── .env.example
│   └── README.md
│
├── openai-sdk-supervisor-app/                  # Task 3-4: OpenAI SDK supervisor
│   ├── agent_server/
│   │   ├── __init__.py
│   │   ├── agent.py                            # Supervisor with handoffs
│   │   ├── sub_agents.py                       # 4 sub-agents
│   │   ├── start_server.py
│   │   └── utils.py
│   ├── tests/
│   │   ├── test_sub_agents.py
│   │   └── test_supervisor.py
│   ├── pyproject.toml
│   ├── databricks.yml
│   ├── .env.example
│   └── README.md
│
├── openai-sdk-swarm-app/                       # Task 5-6: Swarm with peer handoffs
│   ├── agent_server/
│   │   ├── __init__.py
│   │   ├── agent.py                            # Entry agent + handoff routing
│   │   ├── swarm_agents.py                     # Peer agents with transfer functions
│   │   ├── start_server.py
│   │   └── utils.py
│   ├── tests/
│   │   ├── test_swarm_agents.py
│   │   └── test_handoffs.py
│   ├── pyproject.toml
│   ├── databricks.yml
│   ├── .env.example
│   └── README.md
│
├── claude-sdk-orchestrator-app/                # Task 7-8: Orchestrator+Runtime
│   ├── agent_server/
│   │   ├── __init__.py
│   │   ├── agent.py                            # @invoke/@stream entry points
│   │   ├── planner.py                          # Claude planner → structured plan
│   │   ├── runtime.py                          # Deterministic plan executor
│   │   ├── skills.py                           # Pluggable skill registry
│   │   ├── synthesizer.py                      # Claude synthesizer → final report
│   │   ├── models.py                           # Pydantic schemas (Plan, Step, Result)
│   │   ├── start_server.py
│   │   └── utils.py
│   ├── tests/
│   │   ├── test_planner.py
│   │   ├── test_runtime.py
│   │   ├── test_skills.py
│   │   └── test_synthesizer.py
│   ├── pyproject.toml
│   ├── databricks.yml
│   ├── .env.example
│   └── README.md
│
├── claude-sdk-agentic-loop-app/                # Task 9-10: Claude Code-style loop
│   ├── agent_server/
│   │   ├── __init__.py
│   │   ├── agent.py                            # Agentic loop with tool use
│   │   ├── tools.py                            # Tool definitions for Claude
│   │   ├── start_server.py
│   │   └── utils.py
│   ├── tests/
│   │   ├── test_tools.py
│   │   └── test_agent.py
│   ├── pyproject.toml
│   ├── databricks.yml
│   ├── .env.example
│   └── README.md
│
├── langgraph-memory-app/                       # Task 11-12: Memory patterns
│   ├── agent_server/
│   │   ├── __init__.py
│   │   ├── agent.py                            # Supervisor with memory
│   │   ├── memory_tools.py                     # get/save/delete memory tools
│   │   ├── start_server.py
│   │   └── utils.py
│   ├── tests/
│   │   ├── test_memory_tools.py
│   │   └── test_agent_memory.py
│   ├── pyproject.toml
│   ├── databricks.yml
│   ├── .env.example
│   └── README.md
│
├── eval/                                       # Task 13-14: Cross-app evaluation
│   ├── datasets/
│   │   └── equity_research_eval.json           # 25 questions + expected answers
│   ├── scorers/
│   │   ├── __init__.py
│   │   ├── relevance.py                        # Custom relevance scorer
│   │   ├── groundedness.py                     # Citation/source scorer
│   │   └── completeness.py                     # Coverage scorer
│   ├── run_eval.py                             # Evaluate one app
│   ├── run_benchmarks.py                       # Compare all apps
│   ├── pyproject.toml
│   └── README.md
│
└── docs/plans/                                 # This file
```

---

## Task 1: Plain Python Agent — Tool Layer

Build the foundational tool wrappers that call Databricks resources directly. These are reusable across the plain Python agent and serve as the learning baseline for understanding what frameworks abstract away.

**Files:**
- Create: `plain-python-agent-app/agent_server/__init__.py`
- Create: `plain-python-agent-app/agent_server/tools.py`
- Create: `plain-python-agent-app/agent_server/utils.py`
- Create: `plain-python-agent-app/pyproject.toml`
- Create: `plain-python-agent-app/.env.example`
- Create: `plain-python-agent-app/tests/test_tools.py`

- [ ] **Step 1: Create project scaffold**

```bash
mkdir -p plain-python-agent-app/agent_server plain-python-agent-app/tests
```

Create `plain-python-agent-app/pyproject.toml`:
```toml
[project]
name = "plain-python-agent-app"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "databricks-sdk",
    "databricks-vectorsearch",
    "mlflow>=3.3.2",
    "pydantic>=2.11.3",
    "python-dotenv",
    "pyyaml",
    "httpx",
]

[tool.uv]
dev-dependencies = [
    "pytest>=7.4.0",
    "pytest-asyncio>=0.23.0",
]

[project.scripts]
start-server = "agent_server.start_server:main"
```

Create `plain-python-agent-app/.env.example`:
```bash
DATABRICKS_CONFIG_PROFILE=DEFAULT
MLFLOW_TRACKING_URI=databricks://DEFAULT
```

- [ ] **Step 2: Write failing tests for tool wrappers**

Create `plain-python-agent-app/tests/test_tools.py`:
```python
"""Tests for tool definitions and schemas."""
import pytest
from agent_server.tools import TOOL_REGISTRY, get_tool_schemas


def test_tool_registry_has_all_tools():
    assert "company_info" in TOOL_REGISTRY
    assert "sec_search" in TOOL_REGISTRY
    assert "financial_query" in TOOL_REGISTRY
    assert "web_search" in TOOL_REGISTRY


def test_get_tool_schemas_returns_openai_format():
    schemas = get_tool_schemas()
    assert isinstance(schemas, list)
    assert len(schemas) == 4
    for schema in schemas:
        assert schema["type"] == "function"
        assert "function" in schema
        assert "name" in schema["function"]
        assert "description" in schema["function"]
        assert "parameters" in schema["function"]


def test_tool_schema_parameters_have_required_fields():
    schemas = get_tool_schemas()
    company_info = next(s for s in schemas if s["function"]["name"] == "company_info")
    params = company_info["function"]["parameters"]
    assert params["type"] == "object"
    assert "ticker" in params["properties"]
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
cd plain-python-agent-app && uv sync && uv run pytest tests/test_tools.py -v
```
Expected: FAIL — `ModuleNotFoundError: No module named 'agent_server'`

- [ ] **Step 4: Implement tool wrappers**

Create `plain-python-agent-app/agent_server/__init__.py` (empty file).

Create `plain-python-agent-app/agent_server/utils.py`:
```python
"""Databricks auth and config helpers."""
import os
from databricks.sdk import WorkspaceClient


def get_workspace_client() -> WorkspaceClient:
    return WorkspaceClient()


def get_databricks_host() -> str:
    w = get_workspace_client()
    return w.config.host
```

Create `plain-python-agent-app/agent_server/tools.py`:
```python
"""Tool definitions for the plain Python agent.

Each tool is a plain async function with a JSON schema describing its parameters.
No framework — just functions and schemas.
"""
import json
from typing import Any, Callable, Awaitable
from databricks.sdk import WorkspaceClient
from pydantic import BaseModel, Field


# --- Tool Schemas (OpenAI function-calling format) ---

class CompanyInfoParams(BaseModel):
    ticker: str = Field(description="Stock ticker symbol (e.g., AAPL, NVDA)")

class SecSearchParams(BaseModel):
    query: str = Field(description="Search query for SEC 10-K documents")

class FinancialQueryParams(BaseModel):
    query: str = Field(description="Natural language question about financial statements")

class WebSearchParams(BaseModel):
    query: str = Field(description="Web search query for recent news")


# --- Tool Implementations ---

async def company_info(ticker: str) -> str:
    """Look up S&P 500 company metadata by ticker."""
    w = WorkspaceClient()
    result = w.statement_execution.execute_statement(
        warehouse_id=_get_warehouse_id(w),
        statement=f"SELECT * FROM fins_genai.agents.search_company_information_by_stock_ticker('{ticker}')",
    )
    return _format_sql_result(result)


async def sec_search(query: str) -> str:
    """Search SEC 10-K documents via vector search."""
    from databricks.sdk.service.vectorsearch import QueryVectorIndexRequest
    w = WorkspaceClient()
    response = w.vector_search_indexes.query_index(
        index_name="fins_genai.agents.sec_docs_gold_content_vs_index",
        columns=["chunk_id", "file_name", "ticker", "company_name", "year", "page_content"],
        query_text=query,
        num_results=5,
    )
    results = []
    if response.result and response.result.data_array:
        for row in response.result.data_array:
            results.append({
                "ticker": row[2],
                "company": row[3],
                "year": row[4],
                "content": str(row[5])[:500],
            })
    return json.dumps(results, indent=2)


async def financial_query(query: str) -> str:
    """Query financial statements via Genie space."""
    import httpx
    w = WorkspaceClient()
    host = w.config.host
    token = w.config.authenticate()
    # Start Genie conversation
    resp = httpx.post(
        f"{host}/api/2.0/genie/spaces/01f0e835975712dfb706d68f72a93622/start-conversation",
        headers={"Authorization": f"Bearer {token}"},
        json={"content": query},
        timeout=120,
    )
    return resp.text


async def web_search(query: str) -> str:
    """Search the web via Tavily UC function."""
    w = WorkspaceClient()
    result = w.statement_execution.execute_statement(
        warehouse_id=_get_warehouse_id(w),
        statement=f"SELECT fins_genai.agents.search_web_tavily('{query}')",
    )
    return _format_sql_result(result)


def _get_warehouse_id(w: WorkspaceClient) -> str:
    """Get first available SQL warehouse ID."""
    warehouses = list(w.warehouses.list())
    if not warehouses:
        raise RuntimeError("No SQL warehouse available")
    return warehouses[0].id


def _format_sql_result(result) -> str:
    """Format SQL execution result to string."""
    if result.result and result.result.data_array:
        return json.dumps(result.result.data_array, indent=2, default=str)
    return json.dumps({"status": str(result.status)})


# --- Tool Registry ---

TOOL_REGISTRY: dict[str, Callable[..., Awaitable[str]]] = {
    "company_info": company_info,
    "sec_search": sec_search,
    "financial_query": financial_query,
    "web_search": web_search,
}

_TOOL_SCHEMAS = {
    "company_info": CompanyInfoParams,
    "sec_search": SecSearchParams,
    "financial_query": FinancialQueryParams,
    "web_search": WebSearchParams,
}

_TOOL_DESCRIPTIONS = {
    "company_info": "Look up S&P 500 company metadata (sector, industry, location) by stock ticker",
    "sec_search": "Search SEC Form 10-K annual reports for information about risk factors, business strategy, financials",
    "financial_query": "Query balance sheets, income statements, and cash flow statements for financial metrics",
    "web_search": "Search the web for recent news and developments from the last 30 days",
}


def get_tool_schemas() -> list[dict]:
    """Return tool schemas in OpenAI function-calling format."""
    schemas = []
    for name, param_model in _TOOL_SCHEMAS.items():
        schemas.append({
            "type": "function",
            "function": {
                "name": name,
                "description": _TOOL_DESCRIPTIONS[name],
                "parameters": param_model.model_json_schema(),
            }
        })
    return schemas
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
cd plain-python-agent-app && uv run pytest tests/test_tools.py -v
```
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add plain-python-agent-app/
git commit -m "feat: add plain Python agent app with tool layer"
```

---

## Task 2: Plain Python Agent — Tool-Calling Loop

Build the core agentic loop: send messages to LLM → parse tool calls → execute tools → return results → repeat until done. No framework — raw implementation.

**Files:**
- Create: `plain-python-agent-app/agent_server/agent.py`
- Create: `plain-python-agent-app/agent_server/start_server.py`
- Create: `plain-python-agent-app/tests/test_agent.py`
- Create: `plain-python-agent-app/databricks.yml`

- [ ] **Step 1: Write failing test for the agent loop**

Create `plain-python-agent-app/tests/test_agent.py`:
```python
"""Tests for the plain Python agent loop."""
import pytest
from agent_server.agent import PlainPythonAgent
from agent_server.tools import get_tool_schemas


def test_agent_has_system_prompt():
    agent = PlainPythonAgent()
    assert agent.system_prompt is not None
    assert "equity research" in agent.system_prompt.lower()


def test_agent_has_tools():
    agent = PlainPythonAgent()
    schemas = agent.tool_schemas
    assert len(schemas) == 4


def test_agent_max_iterations_default():
    agent = PlainPythonAgent()
    assert agent.max_iterations == 10
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
cd plain-python-agent-app && uv run pytest tests/test_agent.py -v
```
Expected: FAIL — `cannot import name 'PlainPythonAgent'`

- [ ] **Step 3: Implement the agent loop**

Create `plain-python-agent-app/agent_server/agent.py`:
```python
"""Plain Python agent — no framework, raw tool-calling loop.

This implements the fundamental pattern every agent framework abstracts:
1. Send messages + tool schemas to LLM
2. If LLM returns tool_calls → execute them, append results, goto 1
3. If LLM returns text → done
"""
import json
import asyncio
from typing import AsyncGenerator
from databricks.sdk import WorkspaceClient
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)
from agent_server.tools import TOOL_REGISTRY, get_tool_schemas


SYSTEM_PROMPT = """You are an equity research assistant for S&P 500 companies.

You have access to these tools:
- company_info: Look up company metadata (sector, industry, location)
- sec_search: Search SEC 10-K annual reports
- financial_query: Query financial statements (revenue, margins, ratios)
- web_search: Search recent news (last 30 days)

Plan your research, use tools to gather data, then synthesize a clear response.
Always cite your data sources. Only cover S&P 500 companies."""


class PlainPythonAgent:
    """Agent that implements tool-calling loop from scratch."""

    def __init__(self, max_iterations: int = 10):
        self.system_prompt = SYSTEM_PROMPT
        self.tool_schemas = get_tool_schemas()
        self.max_iterations = max_iterations
        self._client = None

    @property
    def client(self):
        if self._client is None:
            w = WorkspaceClient()
            self._client = w.serving_endpoints.get_open_ai_client()
        return self._client

    async def run(self, messages: list[dict]) -> str:
        """Run the agent loop until completion or max iterations."""
        conversation = [{"role": "system", "content": self.system_prompt}] + messages

        for _ in range(self.max_iterations):
            # 1. Call LLM with conversation + tool schemas
            response = self.client.chat.completions.create(
                model="databricks-claude-sonnet-4",
                messages=conversation,
                tools=self.tool_schemas,
            )

            choice = response.choices[0]

            # 2. If no tool calls → we're done
            if not choice.message.tool_calls:
                return choice.message.content or ""

            # 3. Append assistant message with tool calls
            conversation.append(choice.message.model_dump())

            # 4. Execute each tool call and append results
            for tool_call in choice.message.tool_calls:
                func_name = tool_call.function.name
                args = json.loads(tool_call.function.arguments)

                tool_fn = TOOL_REGISTRY.get(func_name)
                if tool_fn is None:
                    result = json.dumps({"error": f"Unknown tool: {func_name}"})
                else:
                    try:
                        result = await tool_fn(**args)
                    except Exception as e:
                        result = json.dumps({"error": str(e)})

                conversation.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result,
                })

        return "Max iterations reached. Here is what I found so far based on the tools I called."


# --- Module-level agent instance ---
_agent = PlainPythonAgent()


@invoke()
async def non_streaming(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    messages = [{"role": m.role, "content": m.content} for m in request.input if hasattr(m, "role")]
    result = await _agent.run(messages)
    return ResponsesAgentResponse(output=[{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": result}]}])


@stream()
async def streaming(request: ResponsesAgentRequest) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    # For plain Python, streaming delegates to non-streaming
    response = await non_streaming(request)
    for item in response.output:
        yield ResponsesAgentStreamEvent(type="response.output_item.done", item=item)
```

- [ ] **Step 4: Create start_server.py**

Create `plain-python-agent-app/agent_server/start_server.py`:
```python
"""MLflow AgentServer entry point."""
import logging
from dotenv import load_dotenv
from mlflow.genai.agent_server import AgentServer

load_dotenv(dotenv_path=".env", override=True)

import agent_server.agent  # noqa: E402

agent_server = AgentServer("ResponsesAgent", enable_chat_proxy=True)
app = agent_server.app


def main():
    agent_server.run(app_import_string="agent_server.start_server:app")
```

- [ ] **Step 5: Create databricks.yml**

Create `plain-python-agent-app/databricks.yml`:
```yaml
bundle:
  name: plain_python_agent

resources:
  experiments:
    agent_experiment:
      name: /Users/${workspace.current_user.userName}/${bundle.name}-${bundle.target}

  apps:
    plain_python_agent:
      name: "agent-plain-python"
      description: "Plain Python agent - no framework, raw tool-calling loop"
      source_code_path: ./
      config:
        command: ["uv", "run", "start-server"]
        env:
          - name: MLFLOW_TRACKING_URI
            value: "databricks"
          - name: MLFLOW_EXPERIMENT_ID
            value_from: "experiment"
      resources:
        - name: 'experiment'
          experiment:
            experiment_id: "${resources.experiments.agent_experiment.id}"
            permission: 'CAN_MANAGE'

targets:
  dev:
    mode: development
    default: true
```

- [ ] **Step 6: Run tests to verify they pass**

```bash
cd plain-python-agent-app && uv run pytest tests/ -v
```
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add plain-python-agent-app/
git commit -m "feat: add plain Python agent with raw tool-calling loop"
```

---

## Task 3: OpenAI SDK Supervisor — Sub-Agents

Build the 4 sub-agents using OpenAI Agents SDK, reusing the same tools as the LangGraph version for direct comparison.

**Files:**
- Create: `openai-sdk-supervisor-app/agent_server/__init__.py`
- Create: `openai-sdk-supervisor-app/agent_server/sub_agents.py`
- Create: `openai-sdk-supervisor-app/agent_server/utils.py`
- Create: `openai-sdk-supervisor-app/pyproject.toml`
- Create: `openai-sdk-supervisor-app/.env.example`
- Create: `openai-sdk-supervisor-app/tests/test_sub_agents.py`

- [ ] **Step 1: Create project scaffold**

```bash
mkdir -p openai-sdk-supervisor-app/agent_server openai-sdk-supervisor-app/tests
```

Create `openai-sdk-supervisor-app/pyproject.toml`:
```toml
[project]
name = "openai-sdk-supervisor-app"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "openai-agents>=0.6.4",
    "databricks-openai>=0.8.0",
    "databricks-sdk",
    "databricks-vectorsearch",
    "mlflow>=3.3.2",
    "pydantic>=2.11.3",
    "python-dotenv",
    "pyyaml",
    "unitycatalog-ai[databricks]",
]

[tool.uv]
dev-dependencies = [
    "pytest>=7.4.0",
    "pytest-asyncio>=0.23.0",
]

[project.scripts]
start-server = "agent_server.start_server:main"
```

- [ ] **Step 2: Write failing tests for sub-agents**

Create `openai-sdk-supervisor-app/tests/test_sub_agents.py`:
```python
"""Tests for OpenAI SDK sub-agent definitions."""
import pytest
from agent_server.sub_agents import (
    company_info_agent,
    sec_retriever_agent,
    financial_analyst_agent,
    web_search_agent,
)


def test_company_info_agent_has_tools():
    assert len(company_info_agent.tools) >= 1
    assert company_info_agent.name == "company_info_agent"


def test_sec_retriever_agent_has_tools():
    assert len(sec_retriever_agent.tools) >= 1
    assert sec_retriever_agent.name == "sec_retriever_agent"


def test_financial_analyst_agent_has_tools():
    assert len(financial_analyst_agent.tools) >= 1
    assert financial_analyst_agent.name == "financial_analyst_agent"


def test_web_search_agent_has_tools():
    assert len(web_search_agent.tools) >= 1
    assert web_search_agent.name == "web_search_agent"
```

- [ ] **Step 3: Run tests to verify they fail**

```bash
cd openai-sdk-supervisor-app && uv sync && uv run pytest tests/test_sub_agents.py -v
```
Expected: FAIL

- [ ] **Step 4: Implement sub-agents**

Create `openai-sdk-supervisor-app/agent_server/__init__.py` (empty).

Create `openai-sdk-supervisor-app/agent_server/utils.py`:
```python
"""Databricks auth helpers for OpenAI SDK."""
import os
from databricks.sdk import WorkspaceClient


def get_databricks_host() -> str:
    w = WorkspaceClient()
    return w.config.host
```

Create `openai-sdk-supervisor-app/agent_server/sub_agents.py`:
```python
"""Four specialized sub-agents using OpenAI Agents SDK.

Each agent mirrors the LangGraph version's capabilities but uses
OpenAI Agents SDK patterns: Agent class, function_tool decorator, handoffs.
"""
import json
import yaml
import os
from agents import Agent, function_tool, ModelSettings
from databricks_openai import VectorSearchRetrieverTool
from unitycatalog.ai.core.databricks import DatabricksFunctionClient
from unitycatalog.ai.openai.toolkit import UCFunctionToolkit

# --- Load config ---
config_path = os.path.join(os.path.dirname(__file__), "../../configs/openai_agent_config.yaml")
with open(config_path) as f:
    config = yaml.safe_load(f)

db_config = config["databricks_config"]
catalog = db_config["catalog"]
schema = db_config["schema"]

# --- Company Info Agent (UC Functions) ---
uc_cfg = config["uc_function_agent_config"]
uc_client = DatabricksFunctionClient()
uc_toolkit = UCFunctionToolkit(
    function_names=[f"{catalog}.{schema}.{fn}" for fn in uc_cfg["uc_functions"]],
    client=uc_client,
)

company_info_agent = Agent(
    name="company_info_agent",
    instructions=uc_cfg["prompt"],
    tools=uc_toolkit.tools,
    model=uc_cfg["llm_config"]["llm_endpoint_name"],
    model_settings=ModelSettings(
        temperature=uc_cfg["llm_config"]["llm_parameters"].get("temperature", 0.0),
        max_tokens=uc_cfg["llm_config"]["llm_parameters"].get("max_tokens", 2000),
    ),
)

# --- SEC Document Retriever Agent ---
rag_cfg = config["rag_agent_config"]
vs_tool = VectorSearchRetrieverTool(
    index_name=f"{catalog}.{schema}.{rag_cfg['index_name']}",
    num_results=5,
    tool_name="search_10k_documents",
    tool_description="Search SEC 10-K annual reports for financial information, risk factors, and business strategy.",
    columns=["chunk_id", "file_name", "ticker", "company_name", "form_type", "year", "page_id", "page_content"],
)

sec_retriever_agent = Agent(
    name="sec_retriever_agent",
    instructions=rag_cfg["prompt"],
    tools=[vs_tool],
    model=rag_cfg["llm_config"]["llm_endpoint_name"],
    model_settings=ModelSettings(
        temperature=rag_cfg["llm_config"]["llm_parameters"].get("temperature", 0.0),
        max_tokens=rag_cfg["llm_config"]["llm_parameters"].get("max_tokens", 2000),
    ),
)

# --- Financial Analyst Agent (Genie) ---
genie_cfg = config.get("genie_agent_config", {})

@function_tool
def query_financial_statements(query: str) -> str:
    """Query financial statements (balance sheet, income statement, cash flow).
    Use for revenue, margins, ratios, and year-over-year comparisons."""
    import httpx
    from agent_server.utils import get_databricks_host
    from databricks.sdk import WorkspaceClient
    w = WorkspaceClient()
    host = get_databricks_host()
    headers = w.api_client.default_headers
    resp = httpx.post(
        f"{host}/api/2.0/genie/spaces/{genie_cfg.get('genie_space_id', '')}/start-conversation",
        headers=headers,
        json={"content": query},
        timeout=120,
    )
    return resp.text

financial_analyst_agent = Agent(
    name="financial_analyst_agent",
    instructions=genie_cfg.get("prompt", "You are a financial metrics analyst."),
    tools=[query_financial_statements],
    model=genie_cfg.get("llm_config", {}).get("llm_endpoint_name", "databricks-claude-sonnet-4"),
)

# --- Web Search Agent ---
web_cfg = config.get("web_search_agent_config", {})
web_toolkit = UCFunctionToolkit(
    function_names=[f"{catalog}.{schema}.{fn}" for fn in web_cfg.get("uc_functions", [])],
    client=uc_client,
)

web_search_agent = Agent(
    name="web_search_agent",
    instructions=web_cfg.get("prompt", "You are a web research agent."),
    tools=web_toolkit.tools,
    model=web_cfg.get("llm_config", {}).get("llm_endpoint_name", "databricks-claude-sonnet-4"),
)
```

- [ ] **Step 5: Run tests to verify they pass**

```bash
cd openai-sdk-supervisor-app && uv run pytest tests/test_sub_agents.py -v
```
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add openai-sdk-supervisor-app/
git commit -m "feat: add OpenAI SDK supervisor app with 4 sub-agents"
```

---

## Task 4: OpenAI SDK Supervisor — Orchestration & Server

Wire sub-agents into a supervisor using OpenAI SDK's `handoff()` pattern and add the MLflow AgentServer.

**Files:**
- Create: `openai-sdk-supervisor-app/agent_server/agent.py`
- Create: `openai-sdk-supervisor-app/agent_server/start_server.py`
- Create: `openai-sdk-supervisor-app/databricks.yml`
- Create: `openai-sdk-supervisor-app/tests/test_supervisor.py`

- [ ] **Step 1: Write failing test**

Create `openai-sdk-supervisor-app/tests/test_supervisor.py`:
```python
"""Tests for OpenAI SDK supervisor agent."""
import pytest
from agent_server.agent import supervisor_agent


def test_supervisor_has_handoffs():
    # Supervisor should have handoff tools to all sub-agents
    tool_names = [t.name if hasattr(t, 'name') else str(t) for t in supervisor_agent.tools]
    # Should have transfer functions for each sub-agent
    assert len(supervisor_agent.tools) >= 4


def test_supervisor_has_instructions():
    assert supervisor_agent.instructions is not None
    assert "research" in supervisor_agent.instructions.lower()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd openai-sdk-supervisor-app && uv run pytest tests/test_supervisor.py -v
```
Expected: FAIL

- [ ] **Step 3: Implement supervisor with handoffs**

Create `openai-sdk-supervisor-app/agent_server/agent.py`:
```python
"""OpenAI SDK Supervisor Agent with handoff-based orchestration.

Key difference from LangGraph:
- LangGraph: supervisor is a compiled graph with explicit edges
- OpenAI SDK: supervisor is an Agent with handoff tools that transfer control
"""
from typing import AsyncGenerator
import mlflow
from agents import Agent, ModelSettings, Runner, handoff, set_default_openai_api, set_default_openai_client
from agents.tracing import set_trace_processors
from databricks_openai import AsyncDatabricksOpenAI
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)
from agent_server.sub_agents import (
    company_info_agent,
    sec_retriever_agent,
    financial_analyst_agent,
    web_search_agent,
)

# --- SDK setup ---
set_default_openai_client(AsyncDatabricksOpenAI())
set_default_openai_api("chat_completions")
set_trace_processors([])
mlflow.openai.autolog()

# --- Supervisor instructions (same prompt as LangGraph version) ---
SUPERVISOR_INSTRUCTIONS = """You are a senior equity research supervisor managing a team of specialized research agents.

Your team:
1. company_info_agent — S&P 500 company metadata (sector, industry, location)
2. sec_retriever_agent — SEC 10-K document search (risk factors, strategy, MD&A)
3. financial_analyst_agent — Financial statements (revenue, margins, ratios)
4. web_search_agent — Recent news (last 30 days)

Workflow:
1. Plan which agents to consult based on the user's question
2. Hand off to each agent in sequence using the transfer functions
3. After gathering data from all needed agents, synthesize a structured report

Always hand off to at least one agent. Never fabricate data."""

# --- Create supervisor ---
supervisor_agent = Agent(
    name="supervisor",
    instructions=SUPERVISOR_INSTRUCTIONS,
    handoffs=[
        handoff(agent=company_info_agent),
        handoff(agent=sec_retriever_agent),
        handoff(agent=financial_analyst_agent),
        handoff(agent=web_search_agent),
    ],
    model="databricks-claude-sonnet-4",
    model_settings=ModelSettings(max_tokens=8000, temperature=0.0),
)


# --- MLflow entry points ---
@invoke()
async def non_streaming(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    messages = [i.model_dump() for i in request.input]
    result = await Runner.run(supervisor_agent, messages)
    return ResponsesAgentResponse(
        output=[item.to_input_item() for item in result.new_items]
    )


@stream()
async def streaming(request: ResponsesAgentRequest) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    messages = [i.model_dump() for i in request.input]
    result = Runner.run_streamed(supervisor_agent, input=messages)
    async for event in result.stream_events():
        if hasattr(event, "type"):
            yield ResponsesAgentStreamEvent(type=event.type, item=getattr(event, "item", None))
```

- [ ] **Step 4: Create start_server.py and databricks.yml**

Create `openai-sdk-supervisor-app/agent_server/start_server.py`:
```python
"""MLflow AgentServer entry point."""
import logging
from dotenv import load_dotenv
from mlflow.genai.agent_server import AgentServer

load_dotenv(dotenv_path=".env", override=True)

import agent_server.agent  # noqa: E402

agent_server = AgentServer("ResponsesAgent", enable_chat_proxy=True)
app = agent_server.app


def main():
    agent_server.run(app_import_string="agent_server.start_server:app")
```

Create `openai-sdk-supervisor-app/databricks.yml`:
```yaml
bundle:
  name: openai_sdk_supervisor

resources:
  experiments:
    agent_experiment:
      name: /Users/${workspace.current_user.userName}/${bundle.name}-${bundle.target}
  apps:
    openai_sdk_supervisor:
      name: "agent-openai-supervisor"
      description: "OpenAI Agents SDK supervisor with 4 sub-agents"
      source_code_path: ./
      config:
        command: ["uv", "run", "start-server"]
        env:
          - name: MLFLOW_TRACKING_URI
            value: "databricks"
          - name: MLFLOW_EXPERIMENT_ID
            value_from: "experiment"
      resources:
        - name: 'experiment'
          experiment:
            experiment_id: "${resources.experiments.agent_experiment.id}"
            permission: 'CAN_MANAGE'
targets:
  dev:
    mode: development
    default: true
```

- [ ] **Step 5: Run tests**

```bash
cd openai-sdk-supervisor-app && uv run pytest tests/ -v
```
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add openai-sdk-supervisor-app/
git commit -m "feat: add OpenAI SDK supervisor with handoff orchestration"
```

---

## Task 5-6: OpenAI SDK Swarm App

Build a swarm architecture where agents hand off to each other directly (no central supervisor). Each agent decides which peer to transfer to based on the query.

**Files:**
- Create: `openai-sdk-swarm-app/` (same scaffold as supervisor app)
- Create: `openai-sdk-swarm-app/agent_server/swarm_agents.py`
- Create: `openai-sdk-swarm-app/agent_server/agent.py`

**Key architectural difference:**
```python
# Swarm: each agent has handoffs to peers
company_info_agent = Agent(
    name="company_info_agent",
    instructions="...After completing your task, hand off to the most relevant next agent...",
    tools=[...uc_tools...],
    handoffs=[sec_retriever_agent, financial_analyst_agent, web_search_agent],
)

# Entry agent routes to the right starting agent
triage_agent = Agent(
    name="triage_agent",
    instructions="Route the user's question to the most appropriate specialist agent.",
    handoffs=[company_info_agent, sec_retriever_agent, financial_analyst_agent, web_search_agent],
)
```

- [ ] **Step 1: Scaffold project** (copy structure from supervisor app, update pyproject.toml name)
- [ ] **Step 2: Write failing tests for swarm agents** — test that each agent has peer handoffs
- [ ] **Step 3: Run tests to verify they fail**
- [ ] **Step 4: Implement swarm agents** — each agent has handoffs to peers + instructions on when to hand off
- [ ] **Step 5: Implement triage entry agent and MLflow server**
- [ ] **Step 6: Run tests**
- [ ] **Step 7: Commit**

```bash
git commit -m "feat: add OpenAI SDK swarm app with peer-to-peer handoffs"
```

---

## Task 7-8: Claude SDK Orchestrator App

Build the Orchestrator + Runtime + Skills architecture using Claude Agent SDK. This is the most architecturally distinct app — the LLM plans once, a pure Python runtime executes the plan, then the LLM synthesizes.

**Files:**
- Create: `claude-sdk-orchestrator-app/agent_server/models.py` — Pydantic schemas
- Create: `claude-sdk-orchestrator-app/agent_server/skills.py` — pluggable skill registry
- Create: `claude-sdk-orchestrator-app/agent_server/planner.py` — Claude structured output → plan
- Create: `claude-sdk-orchestrator-app/agent_server/runtime.py` — deterministic executor
- Create: `claude-sdk-orchestrator-app/agent_server/synthesizer.py` — Claude → final report
- Create: `claude-sdk-orchestrator-app/agent_server/agent.py` — MLflow entry points

- [ ] **Step 1: Scaffold and write models**

Create `claude-sdk-orchestrator-app/agent_server/models.py`:
```python
"""Pydantic models for the Orchestrator + Runtime + Skills architecture."""
from typing import Literal, Optional
from pydantic import BaseModel, Field


class PlanStep(BaseModel):
    skill: Literal["company_info", "sec_search", "financial_query", "web_search"]
    params: dict
    depends_on: list[int] = Field(default_factory=list, description="Indices of steps this depends on")
    description: str


class ResearchPlan(BaseModel):
    reasoning: str = Field(description="Why this plan was chosen")
    steps: list[PlanStep]
    parallel_groups: list[list[int]] = Field(description="Groups of step indices that can run concurrently")


class SkillResult(BaseModel):
    skill: str
    step_index: int
    success: bool
    data: str
    error: Optional[str] = None
```

- [ ] **Step 2: Write failing tests for skills**

```python
# tests/test_skills.py
def test_skill_registry_has_all_skills():
    from agent_server.skills import SKILL_REGISTRY
    assert "company_info" in SKILL_REGISTRY
    assert "sec_search" in SKILL_REGISTRY
    assert "financial_query" in SKILL_REGISTRY
    assert "web_search" in SKILL_REGISTRY

def test_skills_have_descriptions():
    from agent_server.skills import get_skill_descriptions
    descriptions = get_skill_descriptions()
    assert len(descriptions) == 4
    for desc in descriptions:
        assert "name" in desc
        assert "description" in desc
        assert "parameters" in desc
```

- [ ] **Step 3: Implement skills** — same tool functions as plain Python app, wrapped as Skill objects
- [ ] **Step 4: Write failing tests for runtime**

```python
# tests/test_runtime.py
import pytest
from agent_server.runtime import Runtime
from agent_server.models import ResearchPlan, PlanStep

@pytest.mark.asyncio
async def test_runtime_executes_sequential_plan():
    plan = ResearchPlan(
        reasoning="test",
        steps=[PlanStep(skill="company_info", params={"ticker": "AAPL"}, description="test")],
        parallel_groups=[[0]],
    )
    runtime = Runtime(skills=mock_skills)
    results = await runtime.execute(plan)
    assert len(results) == 1
    assert results[0].success
```

- [ ] **Step 5: Implement runtime** — pure Python, no LLM, executes plan with asyncio.gather for parallel groups
- [ ] **Step 6: Write failing tests for planner**
- [ ] **Step 7: Implement planner** — single Claude API call with structured output (tool_use) returning ResearchPlan
- [ ] **Step 8: Implement synthesizer** — single Claude API call taking all SkillResults and producing markdown report
- [ ] **Step 9: Wire up agent.py with MLflow @invoke/@stream decorators**
- [ ] **Step 10: Create databricks.yml, start_server.py**
- [ ] **Step 11: Run all tests**
- [ ] **Step 12: Commit**

```bash
git commit -m "feat: add Claude SDK orchestrator app with runtime + skills architecture"
```

---

## Task 9-10: Claude SDK Agentic Loop App

Build a Claude Code-style agentic loop: LLM decides at each step which tool to call, executes it, sees the result, decides next action. Contrast with the orchestrator app.

**Files:**
- Create: `claude-sdk-agentic-loop-app/agent_server/agent.py`
- Create: `claude-sdk-agentic-loop-app/agent_server/tools.py`

**Key pattern:**
```python
import anthropic

client = anthropic.Anthropic()  # or via Databricks proxy

# Agentic loop
while True:
    response = client.messages.create(
        model="claude-sonnet-4-5-20250514",
        messages=messages,
        tools=tool_definitions,
    )
    if response.stop_reason == "end_turn":
        break  # LLM is done
    # Process tool_use blocks
    for block in response.content:
        if block.type == "tool_use":
            result = await execute_tool(block.name, block.input)
            messages.append(...)  # tool result
```

- [ ] **Step 1: Scaffold project**
- [ ] **Step 2: Write failing tests for tool definitions**
- [ ] **Step 3: Implement tools in Anthropic tool format** (different schema from OpenAI)
- [ ] **Step 4: Write failing test for agentic loop**
- [ ] **Step 5: Implement agentic loop**
- [ ] **Step 6: Wire up MLflow server**
- [ ] **Step 7: Run tests, commit**

```bash
git commit -m "feat: add Claude SDK agentic loop app (Claude Code-style)"
```

---

## Task 11-12: LangGraph Memory App

Add short-term and long-term memory to a LangGraph supervisor using Databricks Lakebase.

**Files:**
- Create: `langgraph-memory-app/agent_server/agent.py`
- Create: `langgraph-memory-app/agent_server/memory_tools.py`

**Key patterns:**
```python
# Short-term: AsyncCheckpointSaver (conversation within a session)
from databricks_langchain import AsyncCheckpointSaver
async with AsyncCheckpointSaver(instance_name=LAKEBASE_INSTANCE_NAME) as checkpointer:
    agent = create_react_agent(model=model, tools=tools, checkpointer=checkpointer)
    config = {"configurable": {"thread_id": thread_id}}

# Long-term: AsyncDatabricksStore (facts across sessions)
from databricks_langchain import AsyncDatabricksStore
async with AsyncDatabricksStore(
    instance_name=LAKEBASE_INSTANCE_NAME,
    embedding_endpoint="databricks-gte-large-en",
    embedding_dims=1024,
) as store:
    # Memory tools: get_user_memory, save_user_memory, delete_user_memory
```

- [ ] **Step 1: Scaffold project with `databricks-langchain[memory]` dependency**
- [ ] **Step 2: Write failing tests for memory tools**
- [ ] **Step 3: Implement memory tools** (get/save/delete) following the factory pattern from the skill reference
- [ ] **Step 4: Write failing test for agent with memory integration**
- [ ] **Step 5: Implement agent with both short-term and long-term memory**
- [ ] **Step 6: Configure databricks.yml with Lakebase resource**
- [ ] **Step 7: Run tests, commit**

```bash
git commit -m "feat: add LangGraph memory app with short-term and long-term Lakebase patterns"
```

---

## Task 13: Evaluation — Datasets & Scorers

Build the evaluation infrastructure for cross-app comparison.

**Files:**
- Create: `eval/datasets/equity_research_eval.json`
- Create: `eval/scorers/relevance.py`
- Create: `eval/scorers/groundedness.py`
- Create: `eval/scorers/completeness.py`
- Create: `eval/pyproject.toml`

- [ ] **Step 1: Create eval dataset** — 25 questions spanning all tool types:
  - 5 company info questions (single agent)
  - 5 SEC document questions (retriever)
  - 5 financial metrics questions (genie)
  - 5 multi-agent questions (requires 2+ agents)
  - 5 comprehensive research questions (requires all agents)

- [ ] **Step 2: Write MLflow scorers**

```python
# eval/scorers/relevance.py
from mlflow.genai.scorers import scorer

@scorer
def relevance_scorer(request, response, expected):
    """Score whether the response addresses the question."""
    ...

# eval/scorers/completeness.py
@scorer
def completeness_scorer(request, response, expected):
    """Score whether all expected data points are present."""
    ...
```

- [ ] **Step 3: Create run_eval.py** — evaluate a single app against the dataset
- [ ] **Step 4: Commit**

```bash
git commit -m "feat: add evaluation framework with datasets and custom MLflow scorers"
```

---

## Task 14: Evaluation — Cross-App Benchmarks

Build the benchmark runner that compares all apps head-to-head.

**Files:**
- Create: `eval/run_benchmarks.py`

- [ ] **Step 1: Implement benchmark runner**

```python
"""Run the same eval dataset against all agent apps and compare."""
# For each app:
#   1. Start server (or hit deployed endpoint)
#   2. Run eval dataset through it
#   3. Score with all scorers
#   4. Collect results
# Compare: accuracy, latency, token usage, cost per query
```

- [ ] **Step 2: Create comparison report template** — markdown table with metrics per app
- [ ] **Step 3: Test with 2 apps** (plain Python + LangGraph supervisor)
- [ ] **Step 4: Commit**

```bash
git commit -m "feat: add cross-app benchmark runner for framework comparison"
```

---

## Build Order Summary

| Task | App | Est. Complexity | Dependencies |
|------|-----|----------------|--------------|
| 1-2 | `plain-python-agent-app` | Low | None |
| 3-4 | `openai-sdk-supervisor-app` | Medium | None |
| 5-6 | `openai-sdk-swarm-app` | Medium | Task 3 (reuses sub-agents pattern) |
| 7-8 | `claude-sdk-orchestrator-app` | High | None |
| 9-10 | `claude-sdk-agentic-loop-app` | Medium | None |
| 11-12 | `langgraph-memory-app` | Medium | Requires Lakebase instance |
| 13 | `eval/` datasets + scorers | Low | None |
| 14 | `eval/` benchmarks | Medium | At least 2 apps completed |

Tasks 1-2, 3-4, 7-8, and 9-10 are independent and can be built in parallel.

---

## Key Learning Outcomes Per App

| App | What You Learn |
|-----|----------------|
| `plain-python-agent-app` | The raw tool-calling loop every framework abstracts away |
| `openai-sdk-supervisor-app` | How OpenAI SDK's handoff pattern compares to LangGraph's supervisor |
| `openai-sdk-swarm-app` | Peer-to-peer agent communication without central coordination |
| `claude-sdk-orchestrator-app` | Separating planning from execution; deterministic runtime; testability |
| `claude-sdk-agentic-loop-app` | Claude's tool_use pattern; comparing Anthropic vs OpenAI agentic loops |
| `langgraph-memory-app` | Short-term vs long-term memory; Lakebase integration patterns |
| `eval/` | Systematic agent evaluation; MLflow scorers; cross-framework benchmarking |
