"""Databricks data tools — company info, SEC search, financial queries, web search.

Ported from claude-sdk-agentic-loop-app with config loaded via MLflow ModelConfig.
"""

import json
import os

import httpx

from agent_server.utils import get_databricks_host, get_workspace_client

# ---------------------------------------------------------------------------
# Config (lazy-loaded to avoid import-time failures when config is missing)
# ---------------------------------------------------------------------------
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "..", "agent_config.yaml")
_tools_cfg = None
_sec_cfg = None
_genie_cfg = None


def _get_config():
    global _tools_cfg, _sec_cfg, _genie_cfg
    if _tools_cfg is None:
        from mlflow.models import ModelConfig

        cfg = ModelConfig(development_config=_CONFIG_PATH)
        _tools_cfg = cfg.get("tools_config")
        _sec_cfg = _tools_cfg["sec_search"]["vector_search"]
        _genie_cfg = _tools_cfg["financial_query"]["genie"]
    return _tools_cfg, _sec_cfg, _genie_cfg


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


async def company_info(ticker: str, search_type: str = "ticker") -> str:
    """Look up S&P 500 company information by ticker or sector group."""
    from unitycatalog.ai.core.databricks import DatabricksFunctionClient

    tools_cfg, _, _ = _get_config()
    client = DatabricksFunctionClient()
    uc_funcs = tools_cfg["company_info"]["uc_functions"]

    if search_type == "sector":
        func_name = uc_funcs["by_sector"]
        result = client.execute_function(func_name, {"sector_group": ticker})
    else:
        func_name = uc_funcs["by_ticker"]
        result = client.execute_function(func_name, {"ticker": ticker})

    return json.dumps(result.to_dict(), default=str)


async def sec_search(query: str, ticker: str = None, year: str = None) -> str:
    """Search SEC 10-K filings with optional ticker and year filters."""
    from databricks.vector_search.client import VectorSearchClient

    _, sec_cfg, _ = _get_config()
    vs_client = VectorSearchClient()
    index = vs_client.get_index(
        endpoint_name=sec_cfg["endpoint"],
        index_name=sec_cfg["index"],
    )

    # Build filters — ticker MUST be lowercase
    filters = {}
    if ticker:
        filters["ticker"] = ticker.lower()
    if year:
        filters["year"] = str(year)

    results = index.similarity_search(
        query_text=query,
        columns=sec_cfg["columns"],
        num_results=sec_cfg["num_results"],
        query_type=sec_cfg["query_type"],
        filters=filters if filters else None,
    )

    return json.dumps(results, default=str)


async def financial_query(query: str) -> str:
    """Query structured financial data via Databricks Genie REST API."""
    host = get_databricks_host()
    w = get_workspace_client()
    token = w.config.token

    _, _, genie_cfg = _get_config()
    space_id = genie_cfg["space_id"]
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


async def web_search(query: str) -> str:
    """Search the web for recent news using Tavily via UC function."""
    from unitycatalog.ai.core.databricks import DatabricksFunctionClient

    tools_cfg, _, _ = _get_config()
    client = DatabricksFunctionClient()
    func_name = tools_cfg["web_search"]["uc_function"]
    result = client.execute_function(func_name, {"query": query})

    return json.dumps(result.to_dict(), default=str)
