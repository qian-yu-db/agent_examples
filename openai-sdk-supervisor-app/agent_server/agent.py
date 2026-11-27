"""OpenAI Agents SDK supervisor agent with handoffs.

This module creates a supervisor agent that delegates to 4 specialist
sub-agents via the OpenAI Agents SDK handoff mechanism. The supervisor
plans research strategies and synthesizes results from sub-agents.

Key SDK concepts demonstrated:
- Agent with handoffs (supervisor pattern)
- Runner.run() for executing agent workflows
- @function_tool for tool definitions
- RECOMMENDED_PROMPT_PREFIX for handoff-aware prompting
"""

import logging
import os
import uuid
from collections.abc import AsyncGenerator

from agents import Agent, Runner
from agents.extensions.handoff_prompt import RECOMMENDED_PROMPT_PREFIX
from mlflow.models import ModelConfig

from agent_server.sub_agents import (
    ALL_SUB_AGENTS,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
_cfg = ModelConfig(development_config=_CONFIG_PATH)
_agent_cfg = _cfg.get("agent_config")
_llm_endpoint = _agent_cfg["llm_config"]["llm_endpoint_name"]

# ---------------------------------------------------------------------------
# Supervisor agent
# ---------------------------------------------------------------------------

supervisor = Agent(
    name="supervisor",
    instructions=RECOMMENDED_PROMPT_PREFIX + "\n\n" + _agent_cfg["supervisor_prompt"],
    handoffs=ALL_SUB_AGENTS,
    model=_llm_endpoint,
)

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
async def handle_invoke(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Handle a non-streaming agent invocation."""
    import mlflow

    mlflow.update_current_trace(tags={"agent_type": "openai_sdk_supervisor"})

    # Convert ResponsesAgentRequest input messages to plain dicts
    messages = []
    for m in request.input:
        if hasattr(m, "role") and hasattr(m, "content"):
            messages.append({"role": m.role, "content": m.content})

    # Run the supervisor agent — Runner handles the full handoff workflow
    result = await Runner.run(supervisor, messages)

    # Extract the final output text
    final_text = result.final_output if isinstance(result.final_output, str) else str(result.final_output)

    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    return ResponsesAgentResponse(
        output=[
            {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": final_text}],
            }
        ]
    )


@stream()
async def handle_stream(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """Handle a streaming agent invocation.

    Runs the full agent workflow and yields the complete response as a single
    event. For true token-level streaming, use Runner.run_streamed() with
    incremental event yielding.
    """
    import mlflow

    mlflow.update_current_trace(tags={"agent_type": "openai_sdk_supervisor"})

    response = await handle_invoke(request)
    for item in response.output:
        yield ResponsesAgentStreamEvent(
            type="response.output_item.done",
            item=item,
        )
