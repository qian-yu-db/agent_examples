"""Runtime — deterministic executor for a ResearchPlan.

Groups steps by their `group` number, then executes groups sequentially.
Within each group, steps run in parallel via asyncio.gather.

No LLM calls here — this is pure control flow.
"""

import asyncio
import logging

from agent_server.models import ResearchPlan, ResearchStep, SkillResult
from agent_server.skills import SKILL_REGISTRY

logger = logging.getLogger(__name__)


async def _execute_step(step: ResearchStep) -> SkillResult:
    """Execute a single research step by dispatching to the skill registry."""
    skill_fn = SKILL_REGISTRY.get(step.skill)
    if skill_fn is None:
        return SkillResult(
            skill=step.skill,
            query=step.query,
            result=f"Unknown skill: {step.skill}",
            success=False,
        )

    try:
        result = await skill_fn(query=step.query, parameters=step.parameters)
        return SkillResult(
            skill=step.skill, query=step.query, result=result, success=True
        )
    except Exception as exc:
        logger.exception("Skill %s failed for query: %s", step.skill, step.query)
        return SkillResult(
            skill=step.skill,
            query=step.query,
            result=f"Error: {exc}",
            success=False,
        )


async def execute_plan(plan: ResearchPlan) -> list[SkillResult]:
    """Execute all steps in a plan, respecting group ordering.

    Steps within the same group run concurrently; groups run sequentially.
    """
    # Bucket steps by group
    groups: dict[int, list[ResearchStep]] = {}
    for step in plan.steps:
        groups.setdefault(step.group, []).append(step)

    results: list[SkillResult] = []
    for group_id in sorted(groups.keys()):
        group_steps = groups[group_id]
        logger.info(
            "Executing group %d (%d step(s)): %s",
            group_id,
            len(group_steps),
            [s.skill for s in group_steps],
        )
        group_results = await asyncio.gather(
            *[_execute_step(step) for step in group_steps]
        )
        results.extend(group_results)

    return results
