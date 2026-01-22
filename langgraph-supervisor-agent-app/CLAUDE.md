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
├── agent_server/           # MLflow Responses API agent
│   ├── agent.py            # Main agent logic, MCP servers, instructions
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
