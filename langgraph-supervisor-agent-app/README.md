# Equity Research Supervisor Agent

A multi-agent supervisor for equity investment research, deployable as a Databricks App.

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                      Supervisor Agent                               │
│  Plans research → Delegates to sub-agents → Synthesizes reports     │
└─────────────────────────────────────────────────────────────────────┘
                              │
        ┌─────────────────────┼─────────────────────┐
        ▼                     ▼                     ▼
┌───────────────┐    ┌───────────────┐    ┌───────────────┐
│ company_info  │    │sec_document   │    │financial      │
│    _agent     │    │  _retriever   │    │_metrics_agent │
│               │    │               │    │               │
│ UC Functions  │    │ Vector Search │    │ Genie Space   │
│ (S&P 500 DB)  │    │ (10-K docs)   │    │ (SQL queries) │
└───────────────┘    └───────────────┘    └───────────────┘
        │                                           │
        └───────────────────┬───────────────────────┘
                            ▼
                   ┌───────────────┐
                   │ web_search    │
                   │    _agent     │
                   │               │
                   │ Tavily API    │
                   │ (last 30 days)│
                   └───────────────┘
```

## Sub-Agents

| Agent | Data Source | Capabilities |
|-------|-------------|--------------|
| `company_info_agent` | UC Functions | S&P 500 company metadata, sector, industry |
| `sec_document_retriever` | Vector Search | 10-K document search (risks, strategy, MD&A) |
| `financial_metrics_agent` | Genie Space | Financial statement SQL queries |
| `web_search_agent` | Tavily API | Real-time news (last 30 days) |

## Quick Start

### 1. Setup Environment

```bash
# Copy environment template
cp .env.example .env.local

# Authenticate with Databricks
databricks auth login

# Update .env.local with your profile and experiment ID
```

### 2. Create MLflow Experiment

```bash
DATABRICKS_USERNAME=$(databricks current-user me | jq -r .userName)
databricks experiments create-experiment /Users/$DATABRICKS_USERNAME/supervisor-agent
```

Add the experiment ID to `.env.local`.

### 3. Run Locally

```bash
# Install dependencies
uv sync

# Start the server
uv run start-app
```

The agent will be available at http://localhost:8000.

### 4. Test the API

```bash
# Streaming request
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{
    "input": [{"role": "user", "content": "Analyze NVIDIA competitive position vs AMD in AI chips"}],
    "stream": true
  }'

# Non-streaming request
curl -X POST http://localhost:8000/invocations \
  -H "Content-Type: application/json" \
  -d '{
    "input": [{"role": "user", "content": "What are the main risks facing Apple?"}]
  }'
```

## Deploy to Databricks Apps

### 1. Create the App

```bash
databricks apps create equity-research-supervisor
```

### 2. Grant Permissions

Grant the App's Service Principal access to:
- Model Serving endpoints (`databricks-claude-sonnet-4`)
- UC Functions (`fins_genai.agents.*`)
- Vector Search Index (`fins_genai.agents.sec_docs_gold_content_vs_index`)
- Genie Space (ID: `01f0e835975712dfb706d68f72a93622`)
- MLflow Experiment

### 3. Sync and Deploy

```bash
DATABRICKS_USERNAME=$(databricks current-user me | jq -r .userName)

# Sync files to workspace
databricks sync . "/Users/$DATABRICKS_USERNAME/equity-research-supervisor"

# Deploy the app
databricks apps deploy equity-research-supervisor \
  --source-code-path /Workspace/Users/$DATABRICKS_USERNAME/equity-research-supervisor
```

### 4. Query Deployed App

```bash
# Get OAuth token (PATs not supported for Apps)
databricks auth token

# Query the app
curl -X POST https://<app-url>.databricksapps.com/invocations \
  -H "Authorization: Bearer <oauth-token>" \
  -H "Content-Type: application/json" \
  -d '{"input": [{"role": "user", "content": "Analyze Microsoft financial health"}]}'
```

## Configuration

### Agent Configuration (`agent_server/agent.py`)

Update these constants to match your environment:

```python
CATALOG = "fins_genai"
SCHEMA = "agents"
GENIE_SPACE_ID = "01f0e835975712dfb706d68f72a93622"
LLM_ENDPOINT = "databricks-claude-sonnet-4"
```

### MCP Servers

The agent uses MCP (Model Context Protocol) servers for tool access:

- **UC Functions**: Company lookup, web search
- **Vector Search**: SEC document retrieval
- **Genie**: Financial metrics queries

## Example Queries

- "Analyze NVIDIA's competitive position vs AMD in AI chips"
- "What are the main risks facing Apple according to their 10-K?"
- "Compare Microsoft and Google's revenue growth over the past 3 years"
- "What's the latest news on Tesla's autonomous driving program?"
- "Provide a comprehensive financial health assessment of Amazon"

## Limitations

- **Scope**: Only S&P 500 companies (private companies not supported)
- **Historical Data**: 10-K filings and financial statements are annual
- **News Recency**: Web search covers last 30 days only
- **Genie Latency**: SQL queries via Genie may take 10-30 seconds
