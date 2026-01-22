# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a multi-agent AI system built on Databricks, integrating LangGraph, OpenAI Agent SDK, and Databricks agents. The project focuses on financial document analysis using SEC 10-K filings with vector search and self-querying capabilities.

## Environment Setup & Commands

### Package Management
- **Package manager**: `uv` (NOT pip, poetry, or conda)
- **Python version**: 3.12+
- **Virtual environment**: `.venv` (managed by uv)

### Core Development Commands
```bash
# Install/update dependencies
uv sync

# Run Python scripts (always use uv run)
uv run python <script.py>

# Add new dependencies
uv add <package>

# Run tests
uv run pytest

# Format code
uv run black src/
uv run isort src/
```

### MLflow Tracking
```bash
# View MLflow UI locally
uv run mlflow ui

# Traces are automatically logged to mlflow.db
```

## Architecture & Key Components

### Configuration Structure
All agent configurations are YAML-based in `configs/`:
- `langgraph_agent_config.yaml`: Main configuration for Databricks agents, vector search, and UC functions
- `openai_agent_config.yaml`: OpenAI agent settings
- `data_prep_config.yaml`: Data preparation settings

Configurations follow the pattern:
```yaml
databricks_config:
  catalog: fins_genai
  schema: agents

<agent_type>_config:
  llm_config:
    llm_endpoint_name: <endpoint>
    llm_parameters: {}
  prompt: |
    <system prompt>
```

### Agent Types

1. **UC Function Agent** (`src/langgraph/multi_agent_supervisor.py`)
   - Calls Unity Catalog functions for S&P 500 company data
   - Functions: `search_company_information_by_stock_ticker`, `search_company_information_by_sector_group`
   - Agent name: `company_info_agent`

2. **Retriever Agents** (`src/langgraph/multi_agent_supervisor.py`)
   - Basic retriever: Uses `VectorSearchRetrieverTool` directly (`retriever_agent_basic`)
   - Self-query retriever: Converts natural language to structured filters (`sec_document_retriever`)
   - **IMPORTANT**: Vector index stores ticker symbols in lowercase ('aapl', not 'AAPL')

3. **Genie Agent** (`src/langgraph/multi_agent_supervisor.py`)
   - Connects to Databricks Genie spaces for financial statement analysis
   - Agent name: `financial_statements_analyst`

4. **Web Search Agent** (`src/langgraph/multi_agent_supervisor.py`)
   - Uses Tavily API via UC function `search_web_tavily`
   - Searches web for news from last 30 days
   - Agent name: `web_search_agent`
   - Tavily config: `include_answer: true`, `search_depth: 'advanced'`, `days: 30`

5. **Multi-Agent Supervisor** (`src/langgraph/multi_agent_supervisor.py`)
   - Orchestrates all sub-agents (uc_function, retriever, genie, web_search)
   - Uses `langgraph_supervisor.create_supervisor()`
   - Plans research, delegates to agents, synthesizes final reports

6. **Deep Research Agent** (`src/langgraph/deep_research_agent.py`)
   - Plan-Execute-Synthesize-Validate architecture
   - Specialized for equity investment research
   - Components: Planner, Executor, Synthesizer, Validator
   - Produces structured markdown investment reports
   - Validates scope (S&P 500 companies only)

### Driver Files

| Driver | Purpose |
|--------|---------|
| `src/langgraph/driver_multi_agent_supervisor.py` | Test multi-agent supervisor workflow |
| `src/langgraph/driver_deep_research.py` | Test deep research agent with various queries |

### Critical Implementation Details

#### Agent Naming Requirements
**IMPORTANT**: Databricks API requires agent/tool names to match pattern `^[a-zA-Z0-9_-]{1,128}$`

- Use snake_case for all agent names (e.g., `company_info_agent`)
- NO spaces allowed (e.g., NOT "Web Search Agent")
- NO special characters (e.g., NOT "S&P 500 Agent")

#### LangGraph Checkpointer
When using a checkpointer, you must provide a `thread_id`:
```python
# With checkpointer
result = agent.invoke(message, config={"configurable": {"thread_id": "session-1"}})

# Without checkpointer (for testing)
agent = graph.compile()  # No checkpointer argument
result = agent.invoke(message)
```

#### LangGraph Visualization
```python
from IPython.display import Image, display
display(Image(agent.get_graph().draw_mermaid_png()))
```

#### Self-Query Retriever Case Sensitivity
The self-query retriever requires special handling for ticker symbols:

**IMPORTANT**: The vector index stores ticker symbols in **lowercase** ('aapl', 'googl', 'nvda'), but the LLM may generate uppercase tickers by default.

Solution: Always use lowercase tickers in:
- Query constructor examples
- AttributeInfo descriptions (explicitly mention "lowercase")
- Any hardcoded ticker references

#### Vector Search Schema
The vector index expects these metadata fields:
- `ticker`: Lowercase string (e.g., 'aapl', 'googl')
- `year`: String (e.g., '2023', not 2023)
- `company_name`: Full company name
- `form_type`: Document type (e.g., '10k')
- `page_id`: Page number as float

### Local vs Databricks Environment

The codebase auto-detects the environment using `src/utils/dev_utils.py`:
- **Local**: Uses Databricks Connect with profile authentication
- **Databricks**: Direct workspace execution

For local development:
```python
# Environment variables are auto-configured in driver.py
os.environ['DATABRICKS_CONFIG_PROFILE'] = 'DEFAULT'  # Update profile name as needed
```

### Project Structure Patterns

- **Agents**: `src/langgraph/` for LangGraph agents, `src/openai_agent_sdk/` for OpenAI
- **Utils**: `src/langgraph/utils/` contains retrievers and specialized components
- **Configs**: All YAML configs use `mlflow.models.ModelConfig` for loading
- **Data prep**: `unstructured_data_preparation/` and `structured_data_preparation/` for ETL

### Testing Patterns

When testing retrievers or agents:
```python
# Always use this pattern for config loading
from mlflow.models import ModelConfig
import os

config_path = os.path.join(os.path.dirname(__file__), "../../configs/langgraph_agent_config.yaml")
cfg = ModelConfig(development_config=config_path)
```

## Known Issues & Solutions

### Issue: Self-query retriever not retrieving documents
**Cause**: Case mismatch - vector index has lowercase tickers, LLM generates uppercase
**Solution**:
1. Ensure all examples in query constructor use lowercase tickers ('aapl', not 'AAPL')
2. Update AttributeInfo descriptions to explicitly state "lowercase"
3. Test with lowercase ticker values in all filters

### Issue: Config file not found errors
**Cause**: Relative path issues
**Solution**: Use `os.path.join(os.path.dirname(__file__), relative_path)`

### Issue: BadRequestError - tool name pattern mismatch
**Cause**: Agent names contain spaces or special characters
**Solution**: Use snake_case names only (e.g., `web_search_agent` not "Web Search Agent")

### Issue: Checkpointer requires thread_id
**Cause**: Graph compiled with checkpointer but no thread_id provided
**Solution**: Either pass `config={"configurable": {"thread_id": "..."}}` or compile without checkpointer

### Issue: GenieAgent not compatible with LangGraph nodes
**Cause**: GenieAgent is not a LangGraph-compatible runnable
**Solution**: Wrap with `create_react_agent()` or use as a tool directly

## Databricks-Specific Notes

- Authentication uses notebook tokens locally (see warnings in output)
- For production, use Service Principal authentication
- Vector Search endpoints must be running and accessible
- Unity Catalog functions require proper permissions
- Tavily web search requires UC function `search_web_tavily` with proper connection setup
