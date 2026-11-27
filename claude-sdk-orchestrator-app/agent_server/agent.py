"""Claude SDK Orchestrator — Plan → Execute → Synthesize pipeline.

Unlike agent-based approaches that let the LLM decide when to call tools,
this orchestrator uses deterministic control flow:

  1. Planner  — one LLM call produces a structured ResearchPlan (JSON)
  2. Runtime  — executes the plan with parallel skill dispatch (no LLM)
  3. Synthesizer — one LLM call turns raw results into a markdown report

Total LLM calls: exactly 2 (plan + synthesize), regardless of complexity.
"""

import logging
from collections.abc import AsyncGenerator

from agent_server.models import ResearchPlan
from agent_server.planner import create_plan
from agent_server.runtime import execute_plan
from agent_server.synthesizer import synthesize

logger = logging.getLogger(__name__)


async def run_pipeline(messages: list[dict]) -> str:
    """Execute the full Plan → Execute → Synthesize pipeline.

    Args:
        messages: Conversation history; the last user message is the question.

    Returns:
        A markdown research report.
    """
    # Extract the question from the last user message
    question = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            question = m.get("content", "")
            break

    if not question:
        return "Please provide a research question."

    # Step 1: Plan
    logger.info("Step 1/3 — Planning research for: %s", question[:100])
    plan: ResearchPlan = await create_plan(question)
    logger.info(
        "Plan: %s (%d steps in %d groups)",
        plan.reasoning,
        len(plan.steps),
        len({s.group for s in plan.steps}),
    )

    # Step 2: Execute
    logger.info("Step 2/3 — Executing %d research steps", len(plan.steps))
    results = await execute_plan(plan)
    succeeded = sum(1 for r in results if r.success)
    logger.info("Execution complete: %d/%d succeeded", succeeded, len(results))

    # Step 3: Synthesize
    logger.info("Step 3/3 — Synthesizing report")
    report = await synthesize(question, results)
    logger.info("Report generated (%d chars)", len(report))

    return report


# ---------------------------------------------------------------------------
# MLflow Agent Server integration — @invoke / @stream decorators
# ---------------------------------------------------------------------------

from mlflow.genai.agent_server import invoke, stream  # noqa: E402
from mlflow.types.responses import (  # noqa: E402
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)


@invoke()
async def non_streaming(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Handle a non-streaming agent invocation."""
    import mlflow

    mlflow.update_current_trace(tags={"agent_type": "claude_sdk_orchestrator"})

    messages = []
    for m in request.input:
        if hasattr(m, "role") and hasattr(m, "content"):
            messages.append({"role": m.role, "content": m.content})

    result = await run_pipeline(messages)

    import uuid

    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    return ResponsesAgentResponse(
        output=[
            {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": result}],
            }
        ]
    )


@stream()
async def streaming(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """Handle a streaming agent invocation.

    Runs the full pipeline, then yields the complete response as a single event.
    """
    import mlflow

    mlflow.update_current_trace(tags={"agent_type": "claude_sdk_orchestrator"})

    response = await non_streaming(request)
    for item in response.output:
        yield ResponsesAgentStreamEvent(
            type="response.output_item.done",
            item=item,
        )
