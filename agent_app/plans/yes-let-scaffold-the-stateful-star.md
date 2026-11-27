# Supervisor API Agent App — Scaffold Plan

## Context

We have been comparing the current `langgraph-supervisor-agent-app/` (client-side LangGraph supervisor loop) against the new Databricks **Supervisor API** (server-managed hosted-tool loop via `DatabricksOpenAI(use_ai_gateway=True).responses.create(...)`).

The five tools the existing LangGraph supervisor orchestrates are already provisioned in the `fevm-azure` workspace (`serverless_stable_bf2875_catalog.agents`):

- `search_company_information_by_stock_ticker` (UC function)
- `search_company_information_by_sector_group` (UC function)
- `search_web_tavily` (UC function, wraps UC HTTP Connection `tavily_api`)
- Genie space `01f1316c774f1fe4acb05d87a9114eae` ("Financial Statements Analysis")
- Knowledge Assistant `sec_10k_assistant` — tile_id `fc5417e4-99d1-4003-b4a9-f2718c146e43`, endpoint `ka-fc5417e4-endpoint`, backed by VS index `sec_docs_gold_content_vs_index`

**Goal**: scaffold a new app `supervisor-api-agent-app/` that mirrors `langgraph-supervisor-agent-app/` structure (same Next.js frontend, same DAB deploy, same start-app script) but replaces the LangGraph multi-agent orchestration with a single `responses.create()` call using the five hosted tools above. Background mode is enabled so long-running research queries do not hit HTTP timeouts. A companion Databricks notebook is added for quick interactive testing of the Supervisor API outside the app.

## Reuse Over New Code

The following are **copied verbatim** from `langgraph-supervisor-agent-app/` (per existing project convention — every agent app has its own full copy of the frontend; see also the `CLAUDE.md` warning about re-running `npm install` after copying):

- `e2e-chatbot-app-next/` — entire Next.js frontend (will run `rm -rf node_modules && npm install` per the documented gotcha)
- `package.json` — root-level Node enablement for Databricks Apps
- `scripts/start_app.py` — `ProcessManager` that boots backend+frontend and streams both logs
- `agent_server/start_server.py` — `AgentServer("ResponsesAgent", enable_chat_proxy=True)` pattern
- `.env.example`, `.env.local` template

The following skills apply and should guide implementation — do not re-derive:

- `.claude/skills/supervisor-api/SKILL.md` — exact `agent_server/agent.py` invoke/stream pattern, tool schemas, permission table
- `.claude/skills/supervisor-api-background-mode/SKILL.md` — background-mode submit/poll pattern
- `.claude/skills/deploy/SKILL.md` — DAB deploy flow (`validate → deploy → run`, profile from `.env`)

## Target Structure

```
supervisor-api-agent-app/                 ← new
├── pyproject.toml                        ← new (minimal deps)
├── package.json                          ← copy from langgraph
├── app.yaml                              ← copy from langgraph
├── databricks.yml                        ← new (different resources block)
├── .env.example                          ← copy from langgraph
├── .env.local                            ← copy from langgraph (gitignored)
├── README.md                             ← new (brief)
├── scripts/
│   └── start_app.py                      ← copy from langgraph
├── agent_server/
│   ├── __init__.py
│   ├── agent.py                          ← new (Supervisor API invoke/stream)
│   ├── agent_config.yaml                 ← new (model, instructions, tool ids)
│   ├── start_server.py                   ← copy from langgraph
│   └── utils.py                          ← trimmed copy (env helpers only)
└── e2e-chatbot-app-next/                 ← copy from langgraph, reinstall deps

agent_infra/supervisor_api_demo/          ← new
└── notebooks/
    └── demo_supervisor_api.py            ← Databricks notebook
```

## Critical Files — Detail

### `supervisor-api-agent-app/pyproject.toml`

Minimal — strip LangGraph deps, add `databricks-openai`.

```toml
[project]
name = "supervisor-api-agent-app"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "fastapi>=0.115.12",
    "uvicorn>=0.34.2",
    "mlflow>=3.8.0rc0",
    "databricks-openai>=0.14.0",
    "databricks-sdk>=0.55.0",
    "python-dotenv",
]

[project.scripts]
start-app = "scripts.start_app:main"
start-server = "agent_server.start_server:main"

[tool.hatch.build.targets.wheel]
packages = ["agent_server", "scripts"]
exclude = ["e2e-chatbot-app-next", "*.md", "*.yaml"]
```

### `supervisor-api-agent-app/agent_server/agent.py`

Per `.claude/skills/supervisor-api/SKILL.md` Step 3, plus background mode per the background-mode skill. Reads tool ids + instructions from `agent_config.yaml` (`mlflow.models.ModelConfig`). Invokes `responses.create(...)` with the five hosted tools. The `instructions` string is a condensed version of `langgraph-supervisor-agent-app/agent_server/agent_config.yaml:270-389` (the existing supervisor prompt) — routing guidance only, no per-sub-agent prompts.

Tools list (literal values confirmed with the workspace):

```python
TOOLS = [
    {"type": "uc_function", "uc_function": {
        "name": "serverless_stable_bf2875_catalog.agents.search_company_information_by_stock_ticker",
        "description": "Lookup S&P 500 company by ticker (e.g. 'AAPL'). Returns sector, industry, location, S&P membership, company age."}},
    {"type": "uc_function", "uc_function": {
        "name": "serverless_stable_bf2875_catalog.agents.search_company_information_by_sector_group",
        "description": "List S&P 500 companies in a sector group (e.g. 'Technology', 'Healthcare')."}},
    {"type": "uc_function", "uc_function": {
        "name": "serverless_stable_bf2875_catalog.agents.search_web_tavily",
        "description": "Real-time web search, last 30 days. Input: query string."}},
    {"type": "knowledge_assistant", "knowledge_assistant": {
        "knowledge_assistant_id": "fc5417e4-99d1-4003-b4a9-f2718c146e43",
        "description": "SEC 10-K filings for S&P 500 companies. Use for risk factors, business strategy, competitive positioning, MD&A, governance. Do NOT use for real-time news or structured financial metrics."}},
    {"type": "genie_space", "genie_space": {
        "id": "01f1316c774f1fe4acb05d87a9114eae",
        "description": "Financial statements SQL analytics: balance sheet, income statement, cash flow by company and fiscal year."}},
]
```

Handlers follow the skill's `@invoke` / `@stream` decorators, with MLflow tracing via `mlflow.openai.autolog()` and session metadata. Long-running path: `background=True` + polling loop, returning `mcp_approval_request` items untouched so the multi-turn approval flow works if the user ever adds an `app` tool later.

### `supervisor-api-agent-app/agent_server/agent_config.yaml`

Much simpler than the LangGraph variant — no per-sub-agent blocks:

```yaml
databricks_config:
  catalog: serverless_stable_bf2875_catalog
  schema: agents
  mlflow_experiment: supervisor_api_agent

supervisor_config:
  model: databricks-claude-sonnet-4-5
  background_mode: true            # enable server-side long-running
  instructions: |
    You are a senior equity research supervisor with four specialized tools:
    1. search_company_information_by_stock_ticker — S&P 500 metadata by ticker
    2. search_company_information_by_sector_group — S&P 500 metadata by sector
    3. search_web_tavily — real-time news (last 30 days)
    4. sec_10k_assistant (knowledge_assistant) — SEC 10-K filings
    5. Financial Statements Analysis (genie_space) — balance sheet / income / cash flow
    [... condensed from langgraph agent_config.yaml lines 270-389, keeping routing
    guidance and scope handling, dropping per-sub-agent role definitions ...]

tools:
  sec_10k_ka_id: fc5417e4-99d1-4003-b4a9-f2718c146e43
  genie_space_id: 01f1316c774f1fe4acb05d87a9114eae
  uc_functions:
    - serverless_stable_bf2875_catalog.agents.search_company_information_by_stock_ticker
    - serverless_stable_bf2875_catalog.agents.search_company_information_by_sector_group
    - serverless_stable_bf2875_catalog.agents.search_web_tavily
```

### `supervisor-api-agent-app/databricks.yml`

Base structure copied from `langgraph-supervisor-agent-app/databricks.yml:1-59`, with these edits:

- `bundle.name: supervisor_api_agent`
- `resources.apps` key renamed to `supervisor_api_agent`; `name: "agent-supervisor-api"`
- **Replace** the `vs_sec_docs` binding (line 38-42 — no longer needed; KA owns the index access) with a KA serving-endpoint binding:
  ```yaml
  - name: 'sec_10k_ka'
    serving_endpoint:
      name: 'ka-fc5417e4-endpoint'
      permission: 'CAN_QUERY'
  ```
- **Change** `llm_endpoint.serving_endpoint.name` from `databricks-claude-sonnet-4` to `databricks-claude-sonnet-4-5` (matches model in `agent_config.yaml`)
- Keep: experiment, three UC function bindings (`uc_ticker_search`, `uc_sector_search`, `uc_web_search`), genie binding (`genie_financials`), LLM endpoint

### `agent_infra/supervisor_api_demo/notebooks/demo_supervisor_api.py`

Databricks notebook (header `# Databricks notebook source`, cells separated by `# COMMAND ----------`) following the pattern in `agent_infra/unstructured_data_preparation/notebooks/*.py`. Cells:

1. Install: `%pip install databricks-openai>=0.14.0 databricks-sdk>=0.55.0 mlflow>=3.8.0rc0` then `dbutils.library.restartPython()`
2. Imports + client: `DatabricksOpenAI(use_ai_gateway=True)`
3. Define `TOOLS` (same literal list as `agent.py`)
4. Smoke test — simple non-streaming: `client.responses.create(model=..., input=[{"type":"message","role":"user","content":"What sector is NVDA in?"}], tools=TOOLS, stream=False)` → print output
5. Routing test — each tool triggered individually (5 cells, one per tool: ticker lookup, sector listing, web search, 10-K risk factors, financial metrics via Genie)
6. Streaming demo — `stream=True` loop printing deltas
7. Background demo — `background=True`, poll with `client.responses.retrieve(id)` until `status == "completed"`
8. Tracing demo — `extra_body={"trace_destination": {...}, "databricks_options": {"return_trace": True}}` and display the returned trace

No config YAML for the notebook — inline constants, in the spirit of `00_parse_chunk_docs.py` which uses widgets + inline values.

### `supervisor-api-agent-app/README.md`

Short: quick-start (mirror the langgraph app's first-15-lines pattern), curl example against `/invocations`, DAB deploy commands. Reference the two skills (`supervisor-api`, `supervisor-api-background-mode`) for deeper docs.

## MLflow Tracing

Preserved end-to-end via the same pattern as `langgraph-supervisor-agent-app`:

1. **`databricks.yml`** declares an MLflow experiment as a first-class DAB resource (copied from `langgraph-supervisor-agent-app/databricks.yml:4-7`) and binds it to the app:
   ```yaml
   resources:
     experiments:
       agent_experiment:
         name: /Users/${workspace.current_user.userName}/${bundle.name}-${bundle.target}
     apps:
       supervisor_api_agent:
         ...
         resources:
           - name: 'experiment'
             experiment:
               experiment_id: "${resources.experiments.agent_experiment.id}"
               permission: 'CAN_MANAGE'
   ```
   Experiment path will resolve to `/Users/<sp>/supervisor_api_agent-dev` (vs the langgraph app's `/Users/<sp>/langgraph_supervisor_agent-dev`) so traces from the two apps are isolated.

2. **`app.yaml`** injects `MLFLOW_EXPERIMENT_ID` from the bound experiment resource (copied from `langgraph-supervisor-agent-app/app.yaml:15-16`), plus the tracking/registry URIs:
   ```yaml
   env:
     - name: MLFLOW_TRACKING_URI
       value: "databricks"
     - name: MLFLOW_REGISTRY_URI
       value: "databricks-uc"
     - name: MLFLOW_EXPERIMENT_ID
       valueFrom: "experiment"
   ```

3. **`agent_server/agent.py`** calls `mlflow.openai.autolog()` at module load (per `.claude/skills/supervisor-api/SKILL.md:106`) — this automatically traces every `client.responses.create(...)` call, including server-side hosted-tool executions.

4. **Per-trace metadata** — both `@invoke` and `@stream` handlers set:
   ```python
   mlflow.update_current_trace(
       metadata={"mlflow.trace.session": request.context.conversation_id}
   )
   ```
   So traces are grouped by conversation in the MLflow UI.

5. **Optional deep tracing via `trace_destination`** — the supervisor-api skill documents writing the full agent-loop trace to a UC table via `extra_body.trace_destination`. The notebook demos this (Cell 8). The app itself does **not** enable it by default (keeps the serving-endpoint trace volume manageable); a toggle in `agent_config.yaml.supervisor_config.trace_destination` can flip it on later.

**Local dev**: `MLFLOW_EXPERIMENT_ID` can be set in `.env.local` (any experiment you create under your user) so traces show up during `uv run start-app` too — same pattern as the langgraph app.

## Permissions Sanity Check (for deploy)

After `bundle run`, the app's service principal must be able to:

| Resource | Permission (from databricks.yml) |
|---|---|
| 3 UC functions | EXECUTE (via `uc_securable FUNCTION`) |
| Genie space `01f1316c77...` | CAN_RUN |
| KA endpoint `ka-fc5417e4-endpoint` | CAN_QUERY |
| `databricks-claude-sonnet-4-5` | CAN_QUERY |
| MLflow experiment | CAN_MANAGE |

One auth gotcha: `search_web_tavily` chains through UC Connection `tavily_api`. Granting `EXECUTE` on the function is not sufficient if the SP also lacks `USE CONNECTION` on `tavily_api`. The existing `langgraph-supervisor-agent-app/databricks.yml` does *not* grant this, which suggests either (a) the connection is already world-readable in this workspace, or (b) a silent failure path. Flag during verification — if Tavily fails, add:

```yaml
- name: 'tavily_connection'
  uc_securable:
    securable_full_name: 'tavily_api'
    securable_type: 'CONNECTION'
    permission: 'USE_CONNECTION'
```

## Verification

End-to-end local smoke test (before deploy):

```bash
cd supervisor-api-agent-app
uv sync
cd e2e-chatbot-app-next && rm -rf node_modules && npm install && cd ..
cp .env.example .env.local        # set DATABRICKS_CONFIG_PROFILE=fevm-azure

# One-terminal hybrid start (per scripts/start_app.py)
uv run start-app                  # starts backend :8000 + frontend :3000

# In another shell, test each tool route
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{"input":[{"type":"message","role":"user","content":"What sector is NVDA in?"}]}'
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{"input":[{"type":"message","role":"user","content":"What are NVIDIA'"'"'s key risk factors from the 2023 10-K?"}]}'   # KA route
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{"input":[{"type":"message","role":"user","content":"What was AAPL revenue in 2023?"}]}'   # Genie route
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{"input":[{"type":"message","role":"user","content":"Latest NVIDIA news"}]}'              # Tavily route
```

Open `http://localhost:3000` and send the same queries through the chat UI; confirm streaming works.

Notebook verification:

```bash
databricks sync ./agent_infra/supervisor_api_demo /Users/q.yu@databricks.com/supervisor_api_demo --profile fevm-azure
# Open the synced notebook in the workspace UI and Run All
```

Deploy verification (after local smoke test passes):

```bash
cd supervisor-api-agent-app
uv run preflight                   # per deploy skill
databricks bundle validate --profile fevm-azure
databricks bundle deploy --profile fevm-azure
databricks bundle run supervisor_api_agent --profile fevm-azure
```

Deployed-app smoke test (OAuth token, per deploy skill):

```bash
TOKEN=$(databricks auth token --profile fevm-azure | jq -r .access_token)
curl -X POST https://<app-url>/invocations \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"input":[{"type":"message","role":"user","content":"hi"}]}'
```

## Out of Scope

- Deep Research (Plan-Execute-Synthesize-Validate) — client-side orchestration, doesn't map to the single-level hosted-tool loop. Keep only in `langgraph-supervisor-agent-app`.
- Self-query retriever — obsoleted; the KA owns retrieval.
- Evaluation harness — existing `eval/` flow can target the new `/invocations` URL unchanged once deployed.
- Replacing LangGraph app — both apps coexist; the new one is an alternative implementation for comparison/demo.
