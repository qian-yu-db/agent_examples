# Supervisor API Agent — Architecture

## What this app is

An equity-research agent for S&P 500 companies, built on the **Databricks Supervisor API (Beta)** — a server-managed, OpenAI-Responses-compatible endpoint that automates the tool-selection loop. The agent server in this project is intentionally thin: it forwards user messages to the Supervisor API with a list of **hosted tools**, then streams results back. Databricks runs the multi-turn tool-calling loop on our behalf.

This is a counterpart to `langgraph-supervisor-agent-app/` in the same repo. Same problem space, same five tools, same frontend — but an entirely different orchestration model.

## What the Supervisor API is

A single endpoint, `POST /ai-gateway/mlflow/v1/responses`, that accepts OpenAI Responses-API–shaped requests plus a `tools` array of **hosted tool types**. For each request, the gateway:

1. Calls the chosen model with the user input and tool schemas
2. When the model emits a tool call, **Databricks executes the tool server-side**
3. Feeds the tool result back to the model
4. Repeats until the model produces a final answer (or hits the hosted loop's limits)

Five hosted tool types are currently supported: `uc_function`, `genie_space`, `knowledge_assistant`, `uc_connection` (for external MCP servers), and `app` (for Databricks Apps). The `uc_connection` and `app` paths trigger a multi-turn user-approval flow; the other three execute transparently inside the hosted loop.

The request/response shape is OpenAI-compatible — the project uses the `databricks-openai` Python SDK (`DatabricksOpenAI(use_ai_gateway=True)`) and the generic `client.responses.create(...)` call, with `background=True` for long-running jobs.

## Our tool inventory

All five tools live in the `fevm-azure` workspace, catalog `serverless_stable_bf2875_catalog`, schema `agents`.

| # | Tool type | Identifier | Purpose |
|---|---|---|---|
| 1 | `uc_function` | `search_company_information_by_stock_ticker` | S&P 500 metadata lookup by ticker — sector, industry, location, membership date |
| 2 | `uc_function` | `search_company_information_by_sector_group` | List all S&P 500 companies in a sector group |
| 3 | `uc_function` | `search_web_tavily` | Real-time web search (last 30 days) — wraps UC HTTP Connection `tavily_api` |
| 4 | `knowledge_assistant` | `sec_10k_assistant` (tile_id `fc5417e4-99d1-…`) | RAG over SEC 10-K filings; backed by Vector Search index `sec_docs_gold_content_vs_index` |
| 5 | `genie_space` | `01f1316c774f1fe4acb05d87a9114eae` — "Financial Statements Analysis" | NL → SQL over balance sheet / income / cash flow tables |

Tool descriptions passed to the API (see `agent_server/agent_config.yaml`) explicitly tell the supervisor LLM when to use each — this is the only routing "code" we write; the rest is model decision-making.

## Request flow

```
User (chat UI / curl)
     │
     ▼
agent_server/start_server.py   ← MLflow AgentServer, port 8000
     │   /invocations → invoke_handler()
     │   /responses   → stream_handler()
     ▼
agent_server/agent.py
     │   mlflow.openai.autolog()   ← traces every responses.create
     │   client.responses.create(
     │       model="databricks-claude-sonnet-4-5",
     │       instructions=<supervisor prompt>,
     │       input=<user turn>,
     │       tools=<5 hosted tools>,
     │       background=True,       ← async, poll to completion
     │   )
     ▼
AI Gateway: POST /ai-gateway/mlflow/v1/responses
     │   1. returns response_id immediately (background mode)
     │   2. server-side loop:
     │        Claude 4.5 decides → calls a hosted tool
     │           • uc_function → executes SQL UDF as calling principal
     │           • knowledge_assistant → queries ka-{prefix}-endpoint
     │           • genie_space → NL→SQL via Genie Conversation API
     │        tool result → back into Claude's context
     │        repeat until final answer
     ▼
agent_server/utils.py: poll_background_response()
     │   client.responses.retrieve(id) every 2s
     │   yield new output items as they appear
     │   exit on terminal status (completed / failed / cancelled)
     ▼
stream_handler: chunk text into word-level SSE deltas → chat UI
```

The hosted loop is opaque from the agent server's perspective. We submit one `responses.create` and poll — we do not see individual tool calls unless we enable trace logging.

## Background mode, in detail

Long research queries ("full analysis of NVIDIA with 10-K risks and latest news") can run minutes, which exceeds typical HTTP timeouts. Background mode decouples submission from completion:

- `responses.create(background=True, stream=False)` returns a `response_id` in milliseconds with `status="queued"` or `"in_progress"`
- `responses.retrieve(response_id)` returns the current response document; we re-read it every 2 seconds
- Each poll's `output` array grows as the hosted loop completes items; we yield only the new ones
- We stop polling on `status="completed"` (or raise on `failed` / `cancelled`)
- Max hosted-loop execution is 30 minutes

Because the hosted API returns full text at once, the stream handler **simulates** streaming by word-chunking message items (10ms per word) so the chat UI shows incremental text. See `agent_server/utils.py:_chunk_text` / `output_item_to_stream_events`.

A subtle gotcha: when the input includes prior assistant messages (a multi-turn conversation), the background response echoes them back at the start of `output`. `_count_history_items()` computes how many to skip so we don't re-emit them to the frontend.

## What changed vs. `langgraph-supervisor-agent-app`

| Aspect | LangGraph version | Supervisor API version |
|---|---|---|
| Orchestration | `langgraph_supervisor.create_supervisor(...)` runs in-process | Databricks runs the tool-calling loop server-side |
| Per-sub-agent prompt | 4 nested agents, each with its own 80–120-line role prompt | One supervisor prompt with tool descriptions; no sub-agents |
| Retrieval | Self-query retriever over VS index, client-side LLM → structured filters | `knowledge_assistant` hosted tool (KA owns retrieval + synthesis) |
| Genie integration | `DatabricksMCPServer(url="…/api/2.0/mcp/genie/{space_id}")` | Native `genie_space` tool type |
| UC functions | `DatabricksMCPServer.from_uc_function(...)` | Native `uc_function` tool type |
| Web search | Same UC function (`search_web_tavily`) wrapped as LangChain tool | Same UC function as a native `uc_function` hosted tool |
| Streaming | LangGraph's native `astream` with node-level events | Simulated word-level deltas from polled background output |
| Code size | `agent.py` ≈ 200 lines + `self_query_retriever.py` 100+ lines + 4 prompts | `agent.py` ≈ 150 lines, one supervisor prompt, no custom retriever |
| Per-call model choice | Fixed at graph build time | `model` parameter per request |
| Deep Research (Plan/Execute/Synthesize/Validate) | Supported (`deep_research_agent.py`) | Not supported — hosted loop is single-level; would need client-side orchestration on top |

**Net effect**: less code, simpler config, but also less flexibility. Client-side patterns like "validate the answer and retry if invalid" disappear because we no longer own the orchestration loop.

## Files you'll touch

| File | Purpose |
|---|---|
| `agent_server/agent.py` | `@invoke` / `@stream` handlers; loads config, builds `TOOLS`, submits the background request |
| `agent_server/agent_config.yaml` | Model, supervisor `instructions`, tool ids, `background_mode` toggle |
| `agent_server/utils.py` | Background-mode polling, streaming helpers, session-id extraction |
| `agent_server/start_server.py` | Boots `AgentServer("ResponsesAgent", enable_chat_proxy=True)` on port 8000 |
| `scripts/start_app.py` | Starts backend (:8000) and frontend (:3000) together for local dev |
| `databricks.yml` | DAB — creates app, MLflow experiment, and all resource bindings |
| `app.yaml` | Databricks Apps runtime config (env vars, command) |
| `pyproject.toml` | `databricks-openai`, `databricks-sdk`, `mlflow` — no LangGraph, no LangChain |

## MLflow tracing

`mlflow.openai.autolog()` in `agent.py` automatically traces every `responses.create` and `responses.retrieve` call. The experiment is declared as a first-class DAB resource in `databricks.yml` and the resolved experiment_id is injected into the app via the `MLFLOW_EXPERIMENT_ID` env var in `app.yaml`.

Each trace carries a `mlflow.trace.session` metadata key set from `request.context.conversation_id`, so multi-turn conversations group cleanly in the MLflow UI.

For **deeper** tracing (every internal hosted-loop step, including individual tool invocations), the Supervisor API supports `extra_body.trace_destination`:

```python
client.responses.create(
    ...,
    extra_body={
        "trace_destination": {
            "catalog_name": "serverless_stable_bf2875_catalog",
            "schema_name": "agents",
            "table_prefix": "agent_traces",
        },
        "databricks_options": {"return_trace": True},
    },
)
```

The app does not enable this by default (keeps trace volume manageable), but the demo notebook shows how to turn it on ad-hoc. Traces land in UC tables `{table_prefix}_spans`, `{table_prefix}_traces`, etc.

## Permissions — which the service principal needs

All declared in `databricks.yml`:

| Resource | Permission |
|---|---|
| 3 UC functions (`search_company_information_by_stock_ticker`, `…_by_sector_group`, `search_web_tavily`) | `EXECUTE` |
| KA serving endpoint `ka-fc5417e4-endpoint` | `CAN_QUERY` |
| Genie space `01f1316c774f1fe4acb05d87a9114eae` | `CAN_RUN` |
| Underlying Genie tables (`balance_sheets`, `income_statements`, `cashflow`) | `SELECT` (see chain gotcha #2 below) |
| LLM serving endpoint `databricks-claude-sonnet-4-5` | `CAN_QUERY` |
| MLflow experiment | `CAN_MANAGE` |

**Chain-gotcha #1 — Genie tables**: a `genie_space` binding with `CAN_RUN` only authorizes running the Genie room. Genie's SQL generation queries the underlying tables **as the app SP**, so the SP also needs `SELECT` on each table referenced by the room. We wire these explicitly in `databricks.yml`:

```yaml
- name: 'genie_table_balance_sheets'
  uc_securable:
    securable_full_name: 'serverless_stable_bf2875_catalog.agents.balance_sheets'
    securable_type: 'TABLE'
    permission: 'SELECT'
# + income_statements, cashflow
```

Without these, Genie returns `PERMISSION_DENIED: Failed to fetch tables for the space. No access to table '...balance_sheets'` in the `function_call_output` body; the supervisor typically recovers by falling back to another tool (the KA in our first deploy), which produces a correct but suboptimal answer.

**Chain-gotcha #2 — Tavily UC Connection**: `search_web_tavily` invokes `http_request(conn => 'tavily_api', …)`. Granting `EXECUTE` on the function is not sufficient in every workspace — the SP may also need `USE CONNECTION` on `tavily_api`. Not wired by default in `databricks.yml`; add the following if Tavily 403s at deploy time:

```yaml
- name: 'tavily_connection'
  uc_securable:
    securable_full_name: 'tavily_api'
    securable_type: 'CONNECTION'
    permission: 'USE_CONNECTION'
```

During local smoke testing, Tavily returned **HTTP 401** from `api.tavily.com` itself — the bearer token stored in secret `agent_secrets/tavily_api_key` was stale. That's a workspace-side data issue, not an app issue; `databricks secrets put-secret agent_secrets tavily_api_key` with a fresh Tavily key resolves it.

## Deploy

```bash
cd supervisor-api-agent-app
databricks bundle validate --profile fevm-azure
databricks bundle deploy   --profile fevm-azure
databricks bundle run supervisor_api_agent --profile fevm-azure
```

After `bundle run`, the app URL appears in CLI output. To invoke it (OAuth only — PATs not supported for Apps):

```bash
TOKEN=$(databricks auth token --profile fevm-azure | jq -r .access_token)
curl -X POST https://<app-url>/invocations \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"input":[{"type":"message","role":"user","content":"What sector is NVDA in?"}]}'
```

## Known limitations (from the Beta docs + our testing)

- **Workspace beta enrollment required** — the `/ai-gateway/mlflow/v1/responses` endpoint returns `404 RESOURCE_DOES_NOT_EXIST` with message "The Supervisor API is not enabled for this workspace. Please enroll in the beta to gain access." until the workspace admin toggles it in Settings → Previews. There can be a short propagation window (~30s) after toggling.
- **Cannot mix hosted and client-side tools** in the same request.
- **Inference parameters are not supported when tools are passed** — `temperature`, `top_p`, etc. are ignored or rejected.
- **`stream` and `background` cannot both be `true`** in the same request.
- **30-minute cap** on a single background response.
- **On-behalf-of (OBO) authorization for Databricks Apps is unsupported** — tools run as the app's service principal; grant permissions accordingly.
- **`uc_connection` and `app` tool types trigger a multi-turn approval flow** — the first response completes with `mcp_approval_request` items rather than a final answer; the frontend must prompt the user and submit a follow-up request with `mcp_approval_response`. Not used here (no `uc_connection` or `app` tools) but `poll_background_response` passes these through untouched so they can be wired up later.

## Testing surfaces

- **Unit smoke test**: `agent_infra/supervisor_api_demo/notebooks/demo_supervisor_api.py` — Databricks notebook that exercises each tool independently plus streaming, background mode, and trace_destination. No dependency on the app server.
- **Local full-stack**: `uv run start-app` — boots backend + Next.js frontend together on `:8000` / `:3000`.
- **Deployed**: invoke via `https://<app-url>/invocations` with OAuth token as shown above.

## Why this architecture is worth trying

- **No orchestration code to maintain** — routing, retries, tool execution all server-managed
- **First-class Databricks integration** — Genie, KA, UC functions, MCP servers all consumed natively
- **Per-request model choice** — swap Claude 4.5 for GPT-5 etc. without redeploying
- **Trace destination** writes every hosted-loop step to UC tables for auditing / eval

## When to prefer `langgraph-supervisor-agent-app` instead

- You need multi-level supervisors or Plan-Execute-Synthesize-Validate flows (see Deep Research Agent there)
- You want to intercept intermediate agent state / re-prompt between steps
- You need custom retrievers that rely on client-side LLM calls (self-query retriever)
- Your workspace does not have the Supervisor API beta enabled
