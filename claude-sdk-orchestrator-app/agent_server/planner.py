"""Planner — uses an LLM to turn a user question into a ResearchPlan.

The planner calls Claude (via the Databricks-hosted endpoint) with
response_format=json_object to produce a structured plan.  No tool_use,
no agentic loop — just a single LLM call that returns JSON.
"""

import logging
import os

from mlflow.models import ModelConfig

from agent_server.models import ResearchPlan
from agent_server.utils import get_workspace_client

logger = logging.getLogger(__name__)

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
_cfg = ModelConfig(development_config=_CONFIG_PATH)
_orch_cfg = _cfg.get("orchestrator_config")


async def create_plan(question: str) -> ResearchPlan:
    """Generate a structured ResearchPlan from a user question.

    Args:
        question: The user's natural-language research question.

    Returns:
        A validated ResearchPlan with steps grouped for parallel execution.
    """
    client = get_workspace_client().serving_endpoints.get_open_ai_client()

    response = client.chat.completions.create(
        model=_orch_cfg["llm_endpoint"],
        messages=[
            {"role": "system", "content": _orch_cfg["planner_prompt"]},
            {"role": "user", "content": question},
        ],
        max_tokens=_orch_cfg.get("max_tokens", 4096),
        temperature=0.0,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content
    logger.info("Planner raw output: %s", raw)

    return ResearchPlan.model_validate_json(raw)
