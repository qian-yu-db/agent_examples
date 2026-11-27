"""Swarm agent definitions with peer-to-peer handoffs.

Unlike the supervisor pattern, there is NO central coordinator. A triage agent
routes the user's question to the right specialist, and specialists can hand off
to each other directly when they need a peer's expertise.

Key SDK concepts demonstrated:
- Peer-to-peer handoffs (circular references between agents)
- Triage agent as entry point (no tools, only handoffs)
- Each specialist owns its tools AND knows when to escalate
"""

import os

from agents import Agent
from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX
from mlflow.models import ModelConfig

from agent_server.tools import company_info, sec_search, financial_query, web_search

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
_cfg = ModelConfig(development_config=_CONFIG_PATH)

_llm_endpoint = _cfg.get("llm_config")["llm_endpoint_name"]

_triage_prompt = _cfg.get("triage_agent_config")["prompt"]
_company_prompt = _cfg.get("company_info_agent_config")["prompt"]
_sec_prompt = _cfg.get("sec_retriever_agent_config")["prompt"]
_financial_prompt = _cfg.get("financial_analyst_agent_config")["prompt"]
_web_prompt = _cfg.get("web_search_agent_config")["prompt"]

# ---------------------------------------------------------------------------
# Step 1: Create specialist agents (handoffs set to empty initially)
# ---------------------------------------------------------------------------

company_info_agent = Agent(
    name="company_info_agent",
    instructions=RECOMMENDED_PROMPT_PREFIX + "\n\n" + _company_prompt,
    tools=[company_info],
    handoffs=[],  # wired up below
    model=_llm_endpoint,
)

sec_retriever_agent = Agent(
    name="sec_retriever_agent",
    instructions=RECOMMENDED_PROMPT_PREFIX + "\n\n" + _sec_prompt,
    tools=[sec_search],
    handoffs=[],  # wired up below
    model=_llm_endpoint,
)

financial_analyst_agent = Agent(
    name="financial_analyst_agent",
    instructions=RECOMMENDED_PROMPT_PREFIX + "\n\n" + _financial_prompt,
    tools=[financial_query],
    handoffs=[],  # wired up below
    model=_llm_endpoint,
)

web_search_agent = Agent(
    name="web_search_agent",
    instructions=RECOMMENDED_PROMPT_PREFIX + "\n\n" + _web_prompt,
    tools=[web_search],
    handoffs=[],  # wired up below
    model=_llm_endpoint,
)

# ---------------------------------------------------------------------------
# Step 2: Wire up peer-to-peer handoffs (circular references)
#
# Each specialist can hand off to any OTHER specialist. This is the key
# difference from the supervisor pattern — agents route among themselves
# without returning to a central coordinator.
# ---------------------------------------------------------------------------

company_info_agent.handoffs = [sec_retriever_agent, financial_analyst_agent, web_search_agent]
sec_retriever_agent.handoffs = [company_info_agent, financial_analyst_agent, web_search_agent]
financial_analyst_agent.handoffs = [company_info_agent, sec_retriever_agent, web_search_agent]
web_search_agent.handoffs = [company_info_agent, sec_retriever_agent, financial_analyst_agent]

# ---------------------------------------------------------------------------
# Step 3: Triage agent — the entry point
#
# The triage agent has NO tools of its own. Its only capability is to
# analyze the user's question and hand off to the right specialist.
# ---------------------------------------------------------------------------

triage_agent = Agent(
    name="triage_agent",
    instructions=RECOMMENDED_PROMPT_PREFIX + "\n\n" + _triage_prompt,
    handoffs=[company_info_agent, sec_retriever_agent, financial_analyst_agent, web_search_agent],
    model=_llm_endpoint,
)
