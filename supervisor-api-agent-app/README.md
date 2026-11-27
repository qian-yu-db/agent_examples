# Supervisor API Agent App

Multi-tool equity-research agent using the **Databricks Supervisor API** (OpenResponses-compatible hosted-tool loop) instead of client-side LangGraph orchestration.

**Five hosted tools** — same problem space as `langgraph-supervisor-agent-app`, but the Supervisor API runs the tool-selection loop server-side:

- `search_company_information_by_stock_ticker` (UC function) — S&P 500 metadata by ticker
- `search_company_information_by_sector_group` (UC function) — S&P 500 metadata by sector
- `search_web_tavily` (UC function) — real-time web search (last 30 days)
- `sec_10k_assistant` (knowledge_assistant) — SEC 10-K filings RAG
- `Financial Statements Analysis` (genie_space) — SQL analytics over financial statements

Background mode is enabled so long multi-tool runs don't hit HTTP timeouts.

## Quick Start

```bash
# One-time
uv sync
cd e2e-chatbot-app-next && rm -rf node_modules && npm install && cd ..
cp .env.example .env.local    # set DATABRICKS_CONFIG_PROFILE=fevm-azure and MLFLOW_EXPERIMENT_ID

# Run backend + frontend together
uv run start-app               # backend :8000, frontend :3000
```

Open `http://localhost:3000` to chat.

## Test API directly

```bash
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{"input":[{"type":"message","role":"user","content":"What sector is NVDA in?"}]}'

curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{"input":[{"type":"message","role":"user","content":"What are NVIDIA'"'"'s key risk factors from the 2023 10-K?"}]}'
```

## Deploy

```bash
uv run preflight
databricks bundle validate --profile fevm-azure
databricks bundle deploy   --profile fevm-azure
databricks bundle run supervisor_api_agent --profile fevm-azure
```

See the `deploy` skill for handling the "app already exists" case (bind vs recreate).

## Architecture

```
Chat UI (:3000) ──/api/chat──> Python agent_server (:8000)
                                    │
                                    └── responses.create(background=True, stream=False)
                                           │
                                           ├── genie_space     (Financial statements SQL)
                                           ├── knowledge_assistant (SEC 10-K RAG)
                                           └── uc_function × 3 (ticker, sector, web)
                                           │
                                    └── poll responses.retrieve(id) every 2s
                                           │
                                           └── yield stream events → UI
```

All routing, tool selection, and multi-turn loops happen server-side in the Databricks AI Gateway. The agent server just submits the request and streams back results.

## Files

| File | What |
|---|---|
| `agent_server/agent.py` | Invoke/stream handlers — single `responses.create()` call |
| `agent_server/agent_config.yaml` | Model, instructions, tool ids |
| `agent_server/utils.py` | Background-mode polling + streaming helpers |
| `agent_server/start_server.py` | MLflow `AgentServer` boot (chat proxy enabled) |
| `scripts/start_app.py` | Starts backend + frontend together |
| `app.yaml` | Databricks Apps runtime config |
| `databricks.yml` | DAB — creates app, MLflow experiment, and resource bindings |

## References

- `.claude/skills/supervisor-api/SKILL.md` — Supervisor API invoke/stream reference
- `.claude/skills/supervisor-api-background-mode/SKILL.md` — background-mode polling details
- `.claude/skills/deploy/SKILL.md` — DAB deploy flow
- `agent_infra/supervisor_api_demo/notebooks/demo_supervisor_api.py` — Databricks notebook for interactive Supervisor API testing
