"""Skill registry — maps skill names to async functions.

Each skill calls the same Databricks tools (UC functions, Vector Search, Genie)
as the other agent apps, but wrapped as simple async callables instead of
framework-specific tool objects.
"""

import json
import logging
import os
from collections.abc import Awaitable, Callable

import httpx
from mlflow.models import ModelConfig

from agent_server.utils import get_databricks_host, get_workspace_client

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
_cfg = ModelConfig(development_config=_CONFIG_PATH)

_tools_cfg = _cfg.get("tools_config")
_sec_cfg = _tools_cfg["sec_search"]["vector_search"]
_genie_cfg = _tools_cfg["financial_query"]["genie"]


# ---------------------------------------------------------------------------
# Skill implementations
# ---------------------------------------------------------------------------


async def company_info_skill(query: str, parameters: dict | None = None) -> str:
    """Look up S&P 500 company information by ticker or sector group."""
    from unitycatalog.ai.core.databricks import DatabricksFunctionClient

    parameters = parameters or {}
    ticker = parameters.get("ticker", query)
    search_type = parameters.get("search_type", "ticker")

    client = DatabricksFunctionClient()
    uc_funcs = _tools_cfg["company_info"]["uc_functions"]

    if search_type == "sector":
        func_name = uc_funcs["by_sector"]
        result = client.execute_function(func_name, {"sector_group": ticker})
    else:
        func_name = uc_funcs["by_ticker"]
        result = client.execute_function(func_name, {"ticker": ticker})

    return json.dumps(result.to_dict(), default=str)


async def sec_search_skill(query: str, parameters: dict | None = None) -> str:
    """Search SEC 10-K filings with optional ticker and year filters."""
    from databricks.vector_search.client import VectorSearchClient

    parameters = parameters or {}

    vs_client = VectorSearchClient()
    index = vs_client.get_index(
        endpoint_name=_sec_cfg["endpoint"],
        index_name=_sec_cfg["index"],
    )

    # Build filters — ticker MUST be lowercase
    filters = {}
    if parameters.get("ticker"):
        filters["ticker"] = parameters["ticker"].lower()
    if parameters.get("year"):
        filters["year"] = str(parameters["year"])

    results = index.similarity_search(
        query_text=query,
        columns=_sec_cfg["columns"],
        num_results=_sec_cfg["num_results"],
        query_type=_sec_cfg["query_type"],
        filters=filters if filters else None,
    )

    return json.dumps(results, default=str)


async def financial_query_skill(query: str, parameters: dict | None = None) -> str:
    """Query structured financial data via Databricks Genie REST API."""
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


async def web_search_skill(query: str, parameters: dict | None = None) -> str:
    """Search the web for recent news using Tavily via UC function."""
    from unitycatalog.ai.core.databricks import DatabricksFunctionClient

    client = DatabricksFunctionClient()
    func_name = _tools_cfg["web_search"]["uc_function"]
    result = client.execute_function(func_name, {"query": query})

    return json.dumps(result.to_dict(), default=str)


# ---------------------------------------------------------------------------
# Skill registry
# ---------------------------------------------------------------------------

SKILL_REGISTRY: dict[str, Callable[..., Awaitable[str]]] = {
    "company_info": company_info_skill,
    "sec_search": sec_search_skill,
    "financial_query": financial_query_skill,
    "web_search": web_search_skill,
}
