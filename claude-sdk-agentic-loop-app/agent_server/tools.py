"""Tool implementations for the Claude SDK agentic loop agent.

Each tool is an async function that returns a JSON-serialized string.
No framework wrappers — just raw Databricks SDK and httpx calls.

This module defines tools in BOTH formats:
1. OpenAI function-calling format (used by Databricks serving endpoints)
2. Claude native tool_use format (for learning/comparison)
"""

import json
import os
from collections.abc import Awaitable, Callable
from typing import Optional

import httpx
from mlflow.models import ModelConfig
from pydantic import BaseModel, Field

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
# Pydantic parameter models
# ---------------------------------------------------------------------------


class CompanyInfoParams(BaseModel):
    """Parameters for the company_info tool."""

    ticker: str = Field(..., description="Stock ticker symbol (e.g. 'AAPL').")
    search_type: str = Field(
        default="ticker",
        description="Search type: 'ticker' to search by ticker, 'sector' to search by sector group.",
    )


class SecSearchParams(BaseModel):
    """Parameters for the sec_search tool."""

    query: str = Field(..., description="Natural language search query for SEC filings.")
    ticker: Optional[str] = Field(
        default=None,
        description="Optional stock ticker to filter results. Will be lowercased automatically.",
    )
    year: Optional[str] = Field(
        default=None,
        description="Optional filing year to filter results (as a string, e.g. '2023').",
    )


class FinancialQueryParams(BaseModel):
    """Parameters for the financial_query tool."""

    query: str = Field(
        ..., description="Natural language question about financial statements."
    )


class WebSearchParams(BaseModel):
    """Parameters for the web_search tool."""

    query: str = Field(..., description="Web search query for recent news and information.")


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


async def company_info(ticker: str, search_type: str = "ticker") -> str:
    """Look up S&P 500 company information by ticker or sector group."""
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


async def sec_search(query: str, ticker: str = None, year: str = None) -> str:
    """Search SEC 10-K filings with optional ticker and year filters."""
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


async def financial_query(query: str) -> str:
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


async def web_search(query: str) -> str:
    """Search the web for recent news using Tavily via UC function."""
    from unitycatalog.ai.core.databricks import DatabricksFunctionClient

    client = DatabricksFunctionClient()
    func_name = _tools_cfg["web_search"]["uc_function"]
    result = client.execute_function(func_name, {"query": query})

    return json.dumps(result.to_dict(), default=str)


# ---------------------------------------------------------------------------
# Tool registry and schema generation
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, Callable[..., Awaitable[str]]] = {
    "company_info": company_info,
    "sec_search": sec_search,
    "financial_query": financial_query,
    "web_search": web_search,
}

_TOOL_METADATA: dict[str, dict] = {
    "company_info": {
        "description": _tools_cfg["company_info"]["description"],
        "params_model": CompanyInfoParams,
    },
    "sec_search": {
        "description": _tools_cfg["sec_search"]["description"],
        "params_model": SecSearchParams,
    },
    "financial_query": {
        "description": _tools_cfg["financial_query"]["description"],
        "params_model": FinancialQueryParams,
    },
    "web_search": {
        "description": _tools_cfg["web_search"]["description"],
        "params_model": WebSearchParams,
    },
}


def get_tool_schemas() -> list[dict]:
    """Return OpenAI function-calling format tool schemas for all registered tools.

    This is the format used by Databricks serving endpoints (OpenAI-compatible).
    """
    schemas = []
    for name, meta in _TOOL_METADATA.items():
        model: type[BaseModel] = meta["params_model"]
        json_schema = model.model_json_schema()

        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": meta["description"].strip(),
                    "parameters": {
                        "type": "object",
                        "properties": json_schema.get("properties", {}),
                        "required": json_schema.get("required", []),
                    },
                },
            }
        )
    return schemas


def get_claude_tool_definitions() -> list[dict]:
    """Return Claude native tool_use format definitions for all registered tools.

    This is the format used by the Anthropic SDK directly (client.messages.create).
    Included for learning/comparison — not used by the Databricks-hosted agent.

    Claude format uses 'input_schema' instead of 'parameters', and the tool
    definitions are flat dicts (no 'type: function' wrapper).
    """
    definitions = []
    for name, meta in _TOOL_METADATA.items():
        model: type[BaseModel] = meta["params_model"]
        json_schema = model.model_json_schema()

        definitions.append(
            {
                "name": name,
                "description": meta["description"].strip(),
                "input_schema": {
                    "type": "object",
                    "properties": json_schema.get("properties", {}),
                    "required": json_schema.get("required", []),
                },
            }
        )
    return definitions
