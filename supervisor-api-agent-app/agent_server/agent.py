"""Supervisor API agent — single hosted-tool loop over 5 Databricks-native tools.

Replaces client-side LangGraph orchestration with `DatabricksOpenAI.responses.create(...)`.
Uses background mode so long-running research queries don't hit HTTP timeouts.

Tool inventory (all provisioned in workspace `fevm-azure`):
  - 3 UC functions: ticker lookup, sector listing, Tavily web search
  - 1 knowledge_assistant: sec_10k_assistant (KA over SEC 10-K filings)
  - 1 genie_space: Financial Statements Analysis
"""

import asyncio
import logging
import os
from pathlib import Path
from typing import AsyncGenerator

import mlflow
import yaml
from databricks.sdk import WorkspaceClient
from mlflow.genai.agent_server import invoke, stream
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

from agent_server.utils import (
    create_supervisor_client,
    get_session_id,
    output_item_to_stream_events,
    poll_background_response,
)

# MLflow tracing — traces every responses.create() automatically.
mlflow.openai.autolog()
logging.getLogger("mlflow.utils.autologging_utils").setLevel(logging.ERROR)
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

_CFG_PATH = Path(__file__).parent / "agent_config.yaml"
with _CFG_PATH.open() as f:
    _CFG = yaml.safe_load(f)

_SUP = _CFG["supervisor_config"]
_TOOLS_CFG = _CFG["tools"]

MODEL: str = _SUP["model"]
INSTRUCTIONS: str = _SUP["instructions"]
BACKGROUND_MODE: bool = bool(_SUP.get("background_mode", True))


def _build_tools() -> list[dict]:
    """Build the TOOLS list passed to responses.create() from agent_config.yaml."""
    tools: list[dict] = []
    for fn in _TOOLS_CFG.get("uc_functions", []):
        tools.append(
            {
                "type": "uc_function",
                "uc_function": {
                    "name": fn["name"],
                    "description": fn["description"].strip(),
                },
            }
        )
    if ka_id := _TOOLS_CFG.get("sec_10k_ka_id"):
        tools.append(
            {
                "type": "knowledge_assistant",
                "knowledge_assistant": {
                    "knowledge_assistant_id": ka_id,
                    "description": (
                        "SEC 10-K filings for S&P 500 companies. Use for risk factors, "
                        "business strategy, competitive positioning, MD&A, governance, "
                        "legal proceedings. Does NOT have real-time news or structured "
                        "financial metrics."
                    ),
                },
            }
        )
    if genie_id := _TOOLS_CFG.get("genie_space_id"):
        tools.append(
            {
                "type": "genie_space",
                "genie_space": {
                    "id": genie_id,
                    "description": (
                        "Financial Statements Analysis via SQL — balance sheet, income "
                        "statement, cash flow by S&P 500 company and fiscal year. Use "
                        "for revenue, margins, ratios, year-over-year comparisons."
                    ),
                },
            }
        )
    return tools


TOOLS: list[dict] = _build_tools()
logger.info(f"[boot] Loaded {len(TOOLS)} hosted tools, background_mode={BACKGROUND_MODE}")


# ---------------------------------------------------------------------------
# Handlers
# ---------------------------------------------------------------------------


def _build_input(request: ResponsesAgentRequest) -> list[dict]:
    return [i.model_dump() for i in request.input]


def _attach_session_metadata(request: ResponsesAgentRequest) -> None:
    if session_id := get_session_id(request):
        mlflow.update_current_trace(
            metadata={"mlflow.trace.session": session_id}
        )


@invoke()
async def invoke_handler(
    request: ResponsesAgentRequest,
) -> ResponsesAgentResponse:
    """Non-streaming endpoint — submits background, polls, returns full output."""
    _attach_session_metadata(request)

    client = create_supervisor_client(WorkspaceClient())
    logger.info(f"[invoke] Submitting model={MODEL}, background={BACKGROUND_MODE}")

    response = await client.responses.create(
        model=MODEL,
        instructions=INSTRUCTIONS,
        input=_build_input(request),
        tools=TOOLS,
        background=BACKGROUND_MODE,
        stream=False,
    )
    logger.info(f"[invoke] Submitted id={response.id}, status={response.status}")

    output_items: list[dict] = []
    async for item in poll_background_response(client, response, request):
        logger.info(
            f"[invoke] item type={item.get('type')}, id={item.get('id')}"
        )
        output_items.append(item)

    logger.info(f"[invoke] Complete: {len(output_items)} output items")
    return ResponsesAgentResponse(output=output_items)


@stream()
async def stream_handler(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """Streaming endpoint — polls background and simulates token-level deltas."""
    _attach_session_metadata(request)

    client = create_supervisor_client(WorkspaceClient())
    logger.info(f"[stream] Submitting model={MODEL}, background={BACKGROUND_MODE}")

    response = await client.responses.create(
        model=MODEL,
        instructions=INSTRUCTIONS,
        input=_build_input(request),
        tools=TOOLS,
        background=BACKGROUND_MODE,
        stream=False,
    )
    logger.info(f"[stream] Submitted id={response.id}, status={response.status}")

    async for item in poll_background_response(client, response, request):
        events = output_item_to_stream_events(item)
        logger.info(
            f"[stream] item type={item.get('type')} → {len(events)} events"
        )
        for event in events:
            yield event
            await asyncio.sleep(0.01)  # visible streaming
    logger.info("[stream] Complete")
