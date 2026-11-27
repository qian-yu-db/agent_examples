"""OpenAI Agents SDK swarm agent with peer-to-peer handoffs.

This module wires the triage agent (entry point) to MLflow's AgentServer
using @invoke / @stream decorators. The Runner handles the full handoff
chain — triage routes to a specialist, specialists may hand off to peers,
and the final specialist's output becomes the response.

Key difference from supervisor: there is no central coordinator that
synthesizes results. Each specialist speaks directly to the user or
passes control to a peer.
"""

import logging
import uuid
from collections.abc import AsyncGenerator

from agents import Runner
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

from agent_server.swarm_agents import triage_agent

logger = logging.getLogger(__name__)


@invoke()
async def handle_invoke(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Handle a non-streaming agent invocation."""
    import mlflow

    mlflow.update_current_trace(tags={"agent_type": "openai_sdk_swarm"})

    # Convert ResponsesAgentRequest input messages to plain dicts
    messages = []
    for m in request.input:
        if hasattr(m, "role") and hasattr(m, "content"):
            messages.append({"role": m.role, "content": m.content})

    # Run the swarm — triage routes to specialists, specialists may hand off to peers
    result = await Runner.run(triage_agent, messages)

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

    Runs the full swarm workflow and yields the complete response as a single
    event. The Runner manages all handoffs internally — triage to specialist,
    specialist to peer — and returns the final agent's output.
    """
    import mlflow

    mlflow.update_current_trace(tags={"agent_type": "openai_sdk_swarm"})

    response = await handle_invoke(request)
    for item in response.output:
        yield ResponsesAgentStreamEvent(
            type="response.output_item.done",
            item=item,
        )
