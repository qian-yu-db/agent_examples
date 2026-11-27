"""Tool implementations using the OpenAI Agents SDK @function_tool decorator.

Each tool wraps a Databricks service (UC functions, Vector Search, Genie, Tavily)
and is decorated with @function_tool for automatic schema generation and registration.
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

_tools_cfg = _cfg.get("tools_config")
_sec_cfg = _tools_cfg["sec_search"]["vector_search"]
_genie_cfg = _tools_cfg["financial_query"]["genie"]


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


@function_tool
def company_info(ticker: str, search_type: str = "ticker") -> str:
    """Look up S&P 500 company information by stock ticker symbol or by sector group.
    Use search_type='ticker' to search by ticker, or search_type='sector' to search by sector."""
    from unitycatalog.ai.core.databricks import DatabricksFunctionClient

    client = DatabricksFunctionClient()
    uc_funcs = _tools_cfg["company_info"]["uc_functions"]

    if search_type == "sector":
        func_name = uc_funcs["by_sector"]
        result = client.execute_function(func_name, {"sector_group": ticker})
    else:
        func_name = uc_funcs["by_ticker"]
        result = client.execute_function(func_name, {"ticker": ticker})

    return json.dumps(result.to_dict(), default=str)


@function_tool
def sec_search(query: str, ticker: str = "", year: str = "") -> str:
    """Search SEC 10-K filings for S&P 500 companies. Supports optional filtering
    by ticker symbol (always use lowercase, e.g. 'aapl') and filing year (as string, e.g. '2023')."""
    from databricks.vector_search.client import VectorSearchClient

    vs_client = VectorSearchClient()
    index = vs_client.get_index(
        endpoint_name=_sec_cfg["endpoint"],
        index_name=_sec_cfg["index"],
    )

    # Build filters — ticker MUST be lowercase
    filters = {}
    if ticker:
        filters["ticker"] = ticker.lower()
    if year:
        filters["year"] = str(year)

    results = index.similarity_search(
        query_text=query,
        columns=_sec_cfg["columns"],
        num_results=_sec_cfg["num_results"],
        query_type=_sec_cfg["query_type"],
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

    space_id = _genie_cfg["space_id"]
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
    func_name = _tools_cfg["web_search"]["uc_function"]
    result = client.execute_function(func_name, {"query": query})

    return json.dumps(result.to_dict(), default=str)
