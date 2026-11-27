"""Sub-agent definitions for the OpenAI Agents SDK supervisor.

Each sub-agent is a specialist with a focused set of tools and instructions.
The supervisor delegates to these agents via handoffs.
"""

import os

from agents import Agent
from mlflow.models import ModelConfig

from agent_server.tools import company_info, sec_search, financial_query, web_search

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
_cfg = ModelConfig(development_config=_CONFIG_PATH)
_agent_cfg = _cfg.get("agent_config")
_llm_endpoint = _agent_cfg["llm_config"]["llm_endpoint_name"]
_sub_prompts = _agent_cfg["sub_agent_prompts"]

# ---------------------------------------------------------------------------
# Sub-agents
# ---------------------------------------------------------------------------

company_info_agent = Agent(
    name="company_info_agent",
    instructions=_sub_prompts["company_info_agent"],
    tools=[company_info],
    model=_llm_endpoint,
)

sec_retriever_agent = Agent(
    name="sec_retriever_agent",
    instructions=_sub_prompts["sec_retriever_agent"],
    tools=[sec_search],
    model=_llm_endpoint,
)

financial_analyst_agent = Agent(
    name="financial_analyst_agent",
    instructions=_sub_prompts["financial_analyst_agent"],
    tools=[financial_query],
    model=_llm_endpoint,
)

web_search_agent = Agent(
    name="web_search_agent",
    instructions=_sub_prompts["web_search_agent"],
    tools=[web_search],
    model=_llm_endpoint,
)

ALL_SUB_AGENTS = [
    company_info_agent,
    sec_retriever_agent,
    financial_analyst_agent,
    web_search_agent,
]
