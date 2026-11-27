"""Synthesizer — uses an LLM to combine skill results into a final report.

Like the planner, this is a single LLM call (not an agent loop).
It receives the original question plus all SkillResults and produces
a markdown report.
"""

import logging
import os

from mlflow.models import ModelConfig

from agent_server.models import SkillResult
from agent_server.utils import get_workspace_client

logger = logging.getLogger(__name__)

_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
_cfg = ModelConfig(development_config=_CONFIG_PATH)
_orch_cfg = _cfg.get("orchestrator_config")


def _format_results(results: list[SkillResult]) -> str:
    """Format skill results into a context block for the synthesizer prompt."""
    sections = []
    for i, r in enumerate(results, 1):
        status = "SUCCESS" if r.success else "FAILED"
        sections.append(
            f"--- Result {i} [{status}] ---\n"
            f"Skill: {r.skill}\n"
            f"Query: {r.query}\n"
            f"Data:\n{r.result}\n"
        )
    return "\n".join(sections)


async def synthesize(question: str, results: list[SkillResult]) -> str:
    """Synthesize skill results into a markdown research report.

    Args:
        question: The original user question.
        results: List of SkillResult objects from the runtime.

    Returns:
        A markdown-formatted research report.
    """
    client = get_workspace_client().serving_endpoints.get_open_ai_client()

    context = _format_results(results)
    user_message = (
        f"Original question: {question}\n\n"
        f"Research results:\n\n{context}"
    )

    response = client.chat.completions.create(
        model=_orch_cfg["llm_endpoint"],
        messages=[
            {"role": "system", "content": _orch_cfg["synthesizer_prompt"]},
            {"role": "user", "content": user_message},
        ],
        max_tokens=_orch_cfg.get("max_tokens", 4096),
        temperature=0.0,
    )

    return response.choices[0].message.content or ""
