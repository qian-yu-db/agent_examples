"""
Supervisor Agent for Equity Investment Research

This agent orchestrates multiple sub-agents to perform comprehensive equity research:
- Company Info Agent: S&P 500 company metadata lookup
- SEC Document Retriever: 10-K document search and analysis
- Financial Metrics Agent: SQL-based financial statement queries (Genie)
- Web Search Agent: Real-time news and market updates (Tavily)
"""

import os
from typing import AsyncGenerator

import mlflow
from databricks_langchain import DatabricksMCPServer, DatabricksMultiServerMCPClient
from langchain.agents import create_agent
from langgraph_supervisor import create_supervisor
from mlflow.genai.agent_server import invoke, stream, get_request_headers
from mlflow.models import ModelConfig
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
    to_chat_completions_input,
)

from agent_server.utils import (
    get_databricks_host_from_env,
    process_agent_astream_events,
    MCPChatDatabricks as ChatDatabricks,  # MCP-compatible ChatDatabricks
)
from agent_server.self_query_retriever import load_self_querying_retriever

mlflow.langchain.autolog()

# Load configuration from YAML
_config_path = os.path.join(os.path.dirname(__file__), "agent_config.yaml")
_config = ModelConfig(development_config=_config_path)

# Databricks configuration
CATALOG = _config.get("databricks_config").get("catalog")
SCHEMA = _config.get("databricks_config").get("schema")

# Agent-specific configuration
_uc_function_config = _config.get("uc_function_agent_config")
_retriever_config = _config.get("retriever_agent_config")
_genie_config = _config.get("genie_agent_config")
_web_search_config = _config.get("web_search_agent_config")
_supervisor_config = _config.get("supervisor_agent_config")

# Genie configuration
GENIE_SPACE_ID = _genie_config.get("genie_space_id")

# LLM endpoints per agent
UC_FUNCTION_LLM_ENDPOINT = _uc_function_config.get("llm_config").get("llm_endpoint_name")
RETRIEVER_LLM_ENDPOINT = _retriever_config.get("llm_config").get("llm_endpoint_name")
GENIE_LLM_ENDPOINT = _genie_config.get("llm_config").get("llm_endpoint_name")
WEB_SEARCH_LLM_ENDPOINT = _web_search_config.get("llm_config").get("llm_endpoint_name")
SUPERVISOR_LLM_ENDPOINT = _supervisor_config.get("llm_config").get("llm_endpoint_name")

# UC Functions configuration
UC_FUNCTIONS = _uc_function_config.get("uc_functions")
WEB_SEARCH_UC_FUNCTIONS = _web_search_config.get("uc_functions")

# Vector Search configuration
VS_INDEX_NAME = _retriever_config.get("vs_index_name")
VS_ENDPOINT_NAME = _retriever_config.get("vs_endpoint_name")
VS_SCHEMA = _retriever_config.get("vs_schema")

# Agent prompts from config
COMPANY_INFO_PROMPT = _uc_function_config.get("prompt")
SEC_RETRIEVER_PROMPT = _retriever_config.get("prompt")
FINANCIAL_METRICS_PROMPT = _genie_config.get("prompt")
WEB_SEARCH_PROMPT = _web_search_config.get("prompt")
SUPERVISOR_PROMPT = _supervisor_config.get("prompt")


async def init_mcp_client() -> DatabricksMultiServerMCPClient:
    """Initialize MCP client with all tool servers."""
    host = get_databricks_host_from_env()

    servers = []

    # UC Functions for company info (from config)
    for func_name in UC_FUNCTIONS:
        servers.append(
            DatabricksMCPServer.from_uc_function(
                catalog=CATALOG,
                schema=SCHEMA,
                function_name=func_name,
                name=f"company-{func_name.replace('search_company_information_by_', '')}",
            )
        )

    # Genie for financial metrics
    servers.append(
        DatabricksMCPServer(
            name="financial-analysis-genie",
            url=f"{host}/api/2.0/mcp/genie/{GENIE_SPACE_ID}",
        )
    )

    # UC Functions for web search (from config)
    for func_name in WEB_SEARCH_UC_FUNCTIONS:
        servers.append(
            DatabricksMCPServer.from_uc_function(
                catalog=CATALOG,
                schema=SCHEMA,
                function_name=func_name,
                name=f"web-search-{func_name.replace('search_web_', '')}",
            )
        )

    return DatabricksMultiServerMCPClient(servers)


async def init_agent():
    """Initialize the supervisor agent with all sub-agents."""
    mcp_client = await init_mcp_client()
    all_tools = await mcp_client.get_tools()

    # Create LLMs for each agent (allows different models per agent)
    uc_function_llm = ChatDatabricks(endpoint=UC_FUNCTION_LLM_ENDPOINT)
    retriever_llm = ChatDatabricks(endpoint=RETRIEVER_LLM_ENDPOINT)
    genie_llm = ChatDatabricks(endpoint=GENIE_LLM_ENDPOINT)
    web_search_llm = ChatDatabricks(endpoint=WEB_SEARCH_LLM_ENDPOINT)
    supervisor_llm = ChatDatabricks(endpoint=SUPERVISOR_LLM_ENDPOINT)

    # Group tools by agent function
    company_tools = [t for t in all_tools if "company" in t.name.lower() or "ticker" in t.name.lower() or "sector" in t.name.lower()]
    genie_tools = [t for t in all_tools if "genie" in t.name.lower() or "financial" in t.name.lower() or "metrics" in t.name.lower()]
    web_tools = [t for t in all_tools if "web" in t.name.lower() or "tavily" in t.name.lower() or "search_web" in t.name.lower()]

    # Get user's forwarded token for Vector Search authentication (OBO)
    headers = get_request_headers()
    user_token = headers.get("x-forwarded-access-token") if headers else None
    workspace_url = get_databricks_host_from_env()
    # Ensure URL has https:// scheme
    if workspace_url and not workspace_url.startswith("http"):
        workspace_url = f"https://{workspace_url}"

    # Create self-query retriever for SEC documents
    self_query_retriever = load_self_querying_retriever(
        model=retriever_llm,
        vs_index_name=f"{CATALOG}.{SCHEMA}.{VS_INDEX_NAME}",
        vs_schema=VS_SCHEMA,
        vs_endpoint_name=VS_ENDPOINT_NAME,
        workspace_url=workspace_url,
        token=user_token
    )
    sec_retriever_tool = self_query_retriever.as_tool(
        name="search_10k_documents",
        description="Search SEC Form 10-K documents with automatic metadata filtering. "
                    "Extracts company ticker (lowercase) and year from natural language queries. "
                    "Use for finding risk factors, business strategy, financial statements, and MD&A."
    )

    # Create sub-agents
    agents = []

    if company_tools:
        agents.append(create_agent(
            model=uc_function_llm,
            tools=company_tools,
            system_prompt=COMPANY_INFO_PROMPT,
            name="company_info_agent"
        ))

    # SEC document retriever with self-query capability
    agents.append(create_agent(
        model=retriever_llm,
        tools=[sec_retriever_tool],
        system_prompt=SEC_RETRIEVER_PROMPT,
        name="sec_document_retriever"
    ))

    if genie_tools:
        agents.append(create_agent(
            model=genie_llm,
            tools=genie_tools,
            system_prompt=FINANCIAL_METRICS_PROMPT,
            name="financial_metrics_agent"
        ))

    if web_tools:
        agents.append(create_agent(
            model=web_search_llm,
            tools=web_tools,
            system_prompt=WEB_SEARCH_PROMPT,
            name="web_search_agent"
        ))

    # Create supervisor
    supervisor = create_supervisor(
        agents=agents,
        model=supervisor_llm,
        prompt=SUPERVISOR_PROMPT,
        output_mode="last_message"
    )

    return supervisor.compile()


@invoke()
async def non_streaming(request: ResponsesAgentRequest) -> ResponsesAgentResponse:
    """Handle non-streaming requests."""
    mlflow.update_current_trace(tags={"agent_type": "langgraph"})

    outputs = [
        event.item
        async for event in streaming(request)
        if event.type == "response.output_item.done"
    ]
    return ResponsesAgentResponse(output=outputs)


@stream()
async def streaming(
    request: ResponsesAgentRequest,
) -> AsyncGenerator[ResponsesAgentStreamEvent, None]:
    """Handle streaming requests."""
    mlflow.update_current_trace(tags={"agent_type": "langgraph"})

    agent = await init_agent()
    messages = {"messages": to_chat_completions_input([i.model_dump() for i in request.input])}

    async for event in process_agent_astream_events(
        agent.astream(input=messages, stream_mode=["updates", "messages"])
    ):
        yield event
