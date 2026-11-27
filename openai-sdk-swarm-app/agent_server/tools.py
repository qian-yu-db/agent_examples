"""Tool implementations using the OpenAI Agents SDK @function_tool decorator.

Each tool wraps a Databricks service (UC functions, Vector Search, Genie, Tavily)
and is decorated with @function_tool for automatic schema generation and registration.

Same tools as the supervisor app — the difference is in agent architecture, not tooling.
"""

import json
import os

import httpx
from agents import function_tool
from mlflow.models import ModelConfig

from agent_server.utils import get_databricks_host, get_workspace_client

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
_cfg = ModelConfig(development_config=_CONFIG_PATH)

_db_cfg = _cfg.get("databricks_config")
CATALOG = _db_cfg["catalog"]
SCHEMA = _db_cfg["schema"]

_tool_cfg = _cfg.get("tool_config")


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


@function_tool
def company_info(ticker: str, search_type: str = "ticker") -> str:
    """Look up S&P 500 company information by stock ticker symbol or by sector group.
    Use search_type='ticker' to search by ticker, or search_type='sector' to search by sector."""
    from unitycatalog.ai.core.databricks import DatabricksFunctionClient

    client = DatabricksFunctionClient()

    if search_type == "sector":
        func_name = f"{CATALOG}.{SCHEMA}.search_company_information_by_sector_group"
        result = client.execute_function(func_name, {"sector_group": ticker})
    else:
        func_name = f"{CATALOG}.{SCHEMA}.search_company_information_by_stock_ticker"
        result = client.execute_function(func_name, {"ticker": ticker})

    return json.dumps(result.to_dict(), default=str)


@function_tool
def sec_search(query: str, ticker: str = "", year: str = "") -> str:
    """Search SEC 10-K filings for S&P 500 companies. Supports optional filtering
    by ticker symbol (always use lowercase, e.g. 'aapl') and filing year (as string, e.g. '2023')."""
    from databricks.vector_search.client import VectorSearchClient

    vs_client = VectorSearchClient()
    index = vs_client.get_index(
        endpoint_name=_tool_cfg["vs_endpoint_name"],
        index_name=f"{CATALOG}.{SCHEMA}.{_tool_cfg['vs_index_name']}",
    )

    # Build filters — ticker MUST be lowercase
    filters = {}
    if ticker:
        filters["ticker"] = ticker.lower()
    if year:
        filters["year"] = str(year)

    results = index.similarity_search(
        query_text=query,
        columns=["chunk_id", "file_name", "ticker", "company_name", "year", "page_content"],
        num_results=5,
        query_type="hybrid",
        filters=filters if filters else None,
    )

    return json.dumps(results, default=str)


@function_tool
async def financial_query(query: str) -> str:
    """Query structured financial statement data (income statements, balance sheets,
    cash flow) via the Databricks Genie API. Use for quantitative financial questions."""
    host = get_databricks_host()
    w = get_workspace_client()
    token = w.config.token

    space_id = _tool_cfg["genie_space_id"]
    url = f"{host}/api/2.0/genie/spaces/{space_id}/start-conversation"

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    payload = {"content": query}

    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(url, headers=headers, json=payload)
        response.raise_for_status()

    return response.text


@function_tool
def web_search(query: str) -> str:
    """Search the web for recent news and information about S&P 500 companies
    using the Tavily search API. Best for current events and news from the last 30 days."""
    from unitycatalog.ai.core.databricks import DatabricksFunctionClient

    client = DatabricksFunctionClient()
    func_name = f"{CATALOG}.{SCHEMA}.search_web_tavily"
    result = client.execute_function(func_name, {"query": query})

    return json.dumps(result.to_dict(), default=str)
