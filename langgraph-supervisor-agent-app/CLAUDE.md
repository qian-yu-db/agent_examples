# CLAUDE.md - Supervisor Agent App

This is a hybrid Python (agent server) + Node.js (frontend) project for equity investment research.

## Quick Start

**Prerequisites:** uv, nvm (Node 20), Databricks CLI

```bash
# Terminal 1: Start agent server (port 8000)
uv sync
uv run start-app

# Terminal 2: Start frontend (port 3000)
cd e2e-chatbot-app-next
npm install
npm run dev
```

Open http://localhost:3000 to use the chat interface.

**Advanced Server Options:**
```bash
uv run start-server --reload   # Hot-reload on code changes
uv run start-server --port 8001
uv run start-server --workers 4
```

**Test API:**
```bash
# Streaming request
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{ "input": [{ "role": "user", "content": "hi" }], "stream": true }'

# Non-streaming request
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{ "input": [{ "role": "user", "content": "hi" }] }'
```

---

## Project Structure

```
supervisor-agent-app/
├── .env.local              # Python/agent env vars (Databricks auth)
├── pyproject.toml          # Python config (excludes frontend from build)
├── package.json            # Root package.json (enables Node.js in Databricks Apps)
├── app.yaml                # Databricks Apps configuration
├── agent_server/           # MLflow Responses API agent
│   ├── agent.py            # Main agent logic, MCP servers, supervisor
│   ├── agent_config.yaml   # Agent configuration (endpoints, prompts, etc.)
│   ├── self_query_retriever.py  # Self-querying retriever for SEC docs
│   ├── start_server.py     # FastAPI server + MLflow setup
│   └── utils.py            # Databricks auth helpers, stream processing
├── scripts/                # Python CLI scripts
│   └── start_app.py        # Manages backend+frontend startup
└── e2e-chatbot-app-next/   # React frontend (separate npm project)
    ├── .env.local          # Frontend env vars (API_PROXY, etc.)
    └── CLAUDE.md           # Detailed frontend documentation
```

---

## Modifying the Agent

**Main file:** `agent_server/agent.py`

When modifying the agent, reference these resources:

1. **databricks-langchain APIs** - Check if existing APIs accomplish the goal
2. **Responses API docs** - https://mlflow.org/docs/latest/genai/serving/responses-agent/
3. **Agent Framework docs** - https://docs.databricks.com/aws/en/generative-ai/agent-framework/
4. **Adding tools** - https://docs.databricks.com/aws/en/generative-ai/agent-framework/agent-tool
5. **LangGraph docs** - https://docs.langchain.com/oss/python/langgraph/overview

---

## databricks-langchain SDK

**Install:** `uv add databricks-langchain`

### ChatDatabricks - LLM Chat Interface
```python
from databricks_langchain import ChatDatabricks

llm = ChatDatabricks(
    endpoint="databricks-claude-3-7-sonnet",
    temperature=0,
    max_tokens=500,
)

# For Responses API agents:
llm = ChatDatabricks(endpoint="my-agent-endpoint", use_responses_api=True)
```

### MCP Client - Tool Integration
```python
from databricks_langchain import DatabricksMCPServer, DatabricksMultiServerMCPClient

# From UC Function
server = DatabricksMCPServer.from_uc_function(
    catalog="main", schema="tools", function_name="send_email", name="email-server"
)

# From Vector Search
server = DatabricksMCPServer.from_vector_search(
    catalog="main", schema="embeddings", index_name="product_docs", name="docs-search"
)

# From Genie Space (get ID from URL: .../genie/rooms/<ID>?o=...)
server = DatabricksMCPServer(
    name="genie",
    url=f"{host}/api/2.0/mcp/genie/<genie-space-id>",
)

# Get tools
client = DatabricksMultiServerMCPClient([server1, server2])
tools = await client.get_tools()
```

### DatabricksVectorSearch
```python
from databricks_langchain import DatabricksVectorSearch

vs = DatabricksVectorSearch(index_name="catalog.schema.index_name")
docs = vs.similarity_search("query", k=5)
```

---

## Authentication Setup

**Option 1: OAuth (Recommended)**
```bash
databricks auth login
```
Set in `.env.local`:
```bash
DATABRICKS_CONFIG_PROFILE=DEFAULT
```

**Option 2: Personal Access Token**
```bash
DATABRICKS_HOST="https://host.databricks.com"
DATABRICKS_TOKEN="dapi_token"
```

---

## MLflow Experiment Setup

```bash
DATABRICKS_USERNAME=$(databricks current-user me | jq -r .userName)
databricks experiments create-experiment /Users/$DATABRICKS_USERNAME/supervisor-agent
```

Add to `.env.local`:
```bash
MLFLOW_EXPERIMENT_ID=<your-experiment-id>
```

---

## Deploying to Databricks Apps

```bash
# Create app
databricks apps create supervisor-agent

# Sync files
DATABRICKS_USERNAME=$(databricks current-user me | jq -r .userName)
databricks sync . "/Users/$DATABRICKS_USERNAME/supervisor-agent"

# Deploy
databricks apps deploy supervisor-agent --source-code-path /Workspace/Users/$DATABRICKS_USERNAME/supervisor-agent

# Query (use OAuth token, PATs not supported)
databricks auth token
curl -X POST <app-url>/invocations \
  -H "Authorization: Bearer <oauth-token>" \
  -H "Content-Type: application/json" \
  -d '{ "input": [{ "role": "user", "content": "hi" }], "stream": true }'
```

---

## Known Issues & Solutions

### After Copying/Cloning Frontend

**Always** delete and reinstall node_modules:
```bash
cd e2e-chatbot-app-next
rm -rf node_modules package-lock.json
npm install
```
Copied `node_modules` contain broken symlinks and hardcoded paths.

### Python Build Fails with "only_include" Error

The frontend folder causes hatchling to fail. Ensure `pyproject.toml` has:
```toml
[tool.hatch.build.targets.wheel]
packages = ["agent_server", "scripts"]
exclude = ["e2e-chatbot-app-next", "*.md", "*.yaml"]
```

### "Not a git repository" Warning

Normal when running from this subfolder. Git tracking is optional and disabled gracefully.

### Port Already in Use

```bash
lsof -ti:8000 | xargs kill -9   # Kill agent server
lsof -ti:3000 | xargs kill -9   # Kill frontend
```

### Virtual Environment Warning

The warning about `VIRTUAL_ENV` mismatch is expected when parent project has its own `.venv`. Safely ignored.

---

## Environment Variables

### Agent Server (`.env.local` in project root)
```bash
DATABRICKS_CONFIG_PROFILE=DEFAULT
MLFLOW_TRACKING_URI=databricks
MLFLOW_REGISTRY_URI=databricks-uc
MLFLOW_EXPERIMENT_ID=<your-experiment-id>
```

### Frontend (`e2e-chatbot-app-next/.env.local`)
```bash
DATABRICKS_CONFIG_PROFILE=DEFAULT
API_PROXY=http://localhost:8000/invocations
CHAT_APP_PORT=3000
```

---

## Adding Dependencies

```bash
# Python (agent server)
uv add <package>

# Node.js (frontend) - from e2e-chatbot-app-next/
npm install <package>
```

---

## Self-Query Retriever

The app uses a self-query retriever (`agent_server/self_query_retriever.py`) that converts natural language queries into structured metadata filters for vector search.

### Key Configuration

**Metadata Fields:**
- `company_name` - Full company name (string)
- `ticker` - Stock ticker in **LOWERCASE** (e.g., 'aapl', not 'AAPL')
- `year` - Year as **STRING** (e.g., '2023', not 2023)

**Dependencies (in `pyproject.toml`):**
```toml
"langchain-classic>=0.2.1",
"langchain-community>=0.3.0",
"databricks-vectorsearch>=0.40",
"lark>=1.1.9",  # Required for query parsing
```

### Usage Pattern
```python
from agent_server.self_query_retriever import load_self_querying_retriever

retriever = load_self_querying_retriever(
    model=llm,
    vs_index_name="catalog.schema.index_name",
    vs_schema={"primary_key": "id", "text": "content", ...},
    vs_endpoint_name="vector-search-endpoint",
    workspace_url="https://workspace.cloud.databricks.com",
    token=user_token  # OBO token for user authentication
)

# Convert to tool for LangGraph agent
tool = retriever.as_tool(
    name="search_10k_documents",
    description="Search SEC 10-K documents with metadata filtering"
)
```

### Common Issues

**No results for known company/year:**
- Verify ticker is lowercase in the vector index
- Verify year is stored as string, not integer
- Check few-shot examples use lowercase tickers

---

## Databricks Apps Hybrid Deployment (Python + Node.js)

This app uses a hybrid architecture with Python backend and Node.js frontend.

### Architecture

```
User Request → Port 8000 (Databricks exposed)
                    ↓
            AgentServer (Python/FastAPI)
                    ↓
        ┌──────────┴──────────┐
        ↓                     ↓
  /invocations          All other paths
  /health               (proxied to frontend)
  /responses                  ↓
        ↓               Port 3000 (Node.js)
   Backend handles      Frontend serves UI
```

### How Chat Proxy Works

The `AgentServer` with `enable_chat_proxy=True` creates a reverse proxy middleware:

```python
# agent_server/start_server.py
agent_server = AgentServer("ResponsesAgent", enable_chat_proxy=True)
```

- **Known routes** (`/invocations`, `/health`, `/responses`, `/agent/info`) → handled by backend
- **All other routes** → proxied to frontend on `CHAT_APP_PORT` (default 3000)

### Required for Hybrid Deployment

**Root-level `package.json`** - Tells Databricks to install Node.js:
```json
{
  "name": "supervisor-agent-app",
  "version": "1.0.0",
  "private": true,
  "engines": { "node": ">=20.0.0" }
}
```

Without this file, Databricks Apps only installs Python runtime and `npm` commands fail.

### Environment Variables (`app.yaml`)
```yaml
env:
  - name: API_PROXY
    value: "http://localhost:8000/invocations"
  - name: CHAT_APP_PORT
    value: "3000"
  - name: CHAT_PROXY_TIMEOUT_SECONDS
    value: "600"
```

---

## Databricks Apps URL Scheme Fix

### Problem
In Databricks Apps, `DATABRICKS_HOST` environment variable does NOT include `https://` prefix.

**Example:** `e2-demo-field-eng.cloud.databricks.com` (no scheme)

This causes `VectorSearchClient` to fail:
```
Invalid URL 'e2-demo-field-eng.cloud.databricks.com/oidc/v1/token': No scheme supplied
```

### Solution
Always add `https://` prefix when using `DATABRICKS_HOST`:

```python
db_host = os.environ.get("DATABRICKS_HOST")
if db_host and not db_host.startswith("http"):
    db_host = f"https://{db_host}"
```

This fix is applied in:
- `agent_server/self_query_retriever.py` - for VectorSearchClient
- `agent_server/agent.py` - for workspace_url passed to retriever

---

## Frontend Features

The frontend (`e2e-chatbot-app-next`) includes:

### Turn Timer
Shows elapsed time for assistant responses with a clock icon.
- **Component:** `client/src/components/elements/turn-timer.tsx`
- **Hook:** `client/src/hooks/use-turn-timer.tsx`
- **Integration:** `client/src/components/messages.tsx` tracks `turnStartTime`

**Proxy-Compatible Implementation:**
The timer uses `turnStartTime` passed from the Messages component (set when `status` becomes `'submitted'`). This ensures accurate timing through the MLflow chat proxy where streaming status may not be properly forwarded.

```
User sends message → status='submitted' → turnStartTime captured
    ↓
AwaitingResponseMessage shows with timer counting
    ↓
Assistant message appears, timer continues
    ↓
status='idle' → timer stops, shows final duration
```

### Agent Trace
Collapsible UI showing agent steps and tool calls during streaming.
- **Component:** `client/src/components/elements/agent-trace.tsx`
- Shows "Working with [Agent Name]..." during streaming
- Shows "[X] agent steps" when complete
- Auto-collapses after response completes

### Greeting & Suggestions
Customized for the Magnificent Seven equity research assistant.
- **Greeting:** `client/src/components/greeting.tsx`
  - Title: "Equity Research Assistant"
  - Subtitle: "I can help you analyze Magnificent Seven companies using SEC filings, financial data, and recent news."
- **Suggestions:** `client/src/components/suggested-actions.tsx`
  - "What are NVIDIA's key risk factors from their latest 10-K?"
  - "Compare Apple and Microsoft revenue trends"
  - "What sector is Tesla in and who are its competitors?"
  - "Latest news on semiconductor industry"

All features are integrated in `client/src/components/message.tsx`.
