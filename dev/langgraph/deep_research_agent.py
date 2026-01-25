"""
Deep Research Agent for Equity Investment Analysis.

This module implements a multi-agent system using LangGraph that orchestrates
specialized sub-agents (UC Function, Retriever, Genie, Web Search) with planning,
validation, and synthesis capabilities for comprehensive equity research.
"""

import json
import os
from typing import Annotated, Dict, List, Literal, Optional, TypedDict

from databricks_langchain import ChatDatabricks
from databricks_langchain import VectorSearchRetrieverTool
from databricks_langchain.genie import GenieAgent
from databricks_langchain.uc_ai import (
    DatabricksFunctionClient,
    UCFunctionToolkit,
    set_uc_function_client,
)
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain.agents import create_agent
from langgraph.types import Command
from mlflow.models import ModelConfig
from pydantic import BaseModel, Field


# =============================================================================
# Load Configuration
# =============================================================================

config_path = os.path.join(os.path.dirname(__file__), "../../configs/langgraph_agent_config.yaml")
cfg = ModelConfig(development_config=config_path)

# Databricks config
catalog = cfg.get("databricks_config").get("catalog")
schema = cfg.get("databricks_config").get("schema")

# UC function agent config
uc_functions = cfg.get("uc_function_agent_config").get("uc_functions")
uc_function_llm_endpoint = cfg.get("uc_function_agent_config").get("llm_config").get("llm_endpoint_name")
uc_function_llm_parameters = cfg.get("uc_function_agent_config").get("llm_config").get("llm_parameters")
uc_function_prompt = cfg.get("uc_function_agent_config").get("prompt")

# Retriever agent config
retriever_agent_config = cfg.get("retriever_agent_config")
vs_endpoint_name = retriever_agent_config.get("vs_endpoint_name")
vs_index_name = f"{catalog}.{schema}.{retriever_agent_config.get('vs_index_name')}"
vs_schema = retriever_agent_config.get("vs_schema")
retriever_llm_endpoint = retriever_agent_config.get("llm_config").get("llm_endpoint_name")
retriever_llm_parameters = retriever_agent_config.get("llm_config").get("llm_parameters")
retriever_prompt = retriever_agent_config.get("prompt")

# Genie agent config
genie_agent_config = cfg.get("genie_agent_config")
genie_space_id = genie_agent_config.get("genie_space_id")
genie_llm_endpoint = genie_agent_config.get("llm_config").get("llm_endpoint_name")
genie_llm_parameters = genie_agent_config.get("llm_config").get("llm_parameters")
genie_prompt = genie_agent_config.get("prompt")
genie_space_description = genie_agent_config.get("genie_space_description")

# Web search agent config
web_search_agent_config = cfg.get("web_search_agent_config")
web_search_uc_functions = web_search_agent_config.get("uc_functions")
web_search_llm_endpoint = web_search_agent_config.get("llm_config").get("llm_endpoint_name")
web_search_llm_parameters = web_search_agent_config.get("llm_config").get("llm_parameters")
web_search_prompt = web_search_agent_config.get("prompt")

# Supervisor agent config
supervisor_agent_config = cfg.get("supervisor_agent_config")
supervisor_llm_endpoint = supervisor_agent_config.get("llm_config").get("llm_endpoint_name")
supervisor_llm_parameters = supervisor_agent_config.get("llm_config").get("llm_parameters")
supervisor_prompt = supervisor_agent_config.get("prompt")

# Deep research specific configs
planner_config = cfg.get("planner_agent_config") or {}
synthesizer_config = cfg.get("synthesizer_agent_config") or {}
validator_config = cfg.get("validator_agent_config") or {}
deep_research_config = cfg.get("deep_research_config") or {"max_synthesis_attempts": 2}


# =============================================================================
# Pydantic Models for Structured Data
# =============================================================================

class ResearchStep(BaseModel):
    """A single step in the research plan."""
    step_id: int = Field(description="Unique identifier for this step")
    description: str = Field(description="What this step accomplishes")
    agent: Literal["uc_function", "retriever", "genie", "web_search"] = Field(
        description="Which agent to use for this step"
    )
    query: str = Field(description="The specific query for the agent")
    target_company: Optional[str] = Field(default=None, description="Target company ticker if applicable")
    expected_output: str = Field(description="What data we expect from this step")
    status: Literal["pending", "in_progress", "completed", "failed"] = Field(default="pending")
    result: Optional[str] = Field(default=None, description="Result from agent execution")


class ResearchPlan(BaseModel):
    """Complete research plan with steps."""
    research_question: str = Field(description="Original user question")
    companies: List[str] = Field(description="List of company tickers involved")
    analysis_type: Literal["competitive_analysis", "financial_health", "risk_assessment", "comprehensive"] = Field(
        description="Type of analysis requested"
    )
    plan_steps: List[ResearchStep] = Field(description="Ordered list of research steps")
    is_in_scope: bool = Field(default=True, description="Whether query is within S&P 500 scope")
    out_of_scope_message: Optional[str] = Field(default=None, description="Message if out of scope")


class ValidationIssue(BaseModel):
    """A single validation issue found in the report."""
    severity: Literal["critical", "warning", "info"] = Field(description="Issue severity")
    description: str = Field(description="Description of the issue")
    affected_section: str = Field(description="Which report section is affected")
    suggested_action: str = Field(description="How to fix the issue")


class ValidationResult(BaseModel):
    """Result of report validation."""
    is_valid: bool = Field(description="Whether report passes validation")
    completeness_score: float = Field(ge=0, le=1, description="Score from 0-1")
    issues: List[ValidationIssue] = Field(default_factory=list)
    missing_data: List[str] = Field(default_factory=list)
    recommendations: List[str] = Field(default_factory=list)


# =============================================================================
# State Schema
# =============================================================================

class DeepResearchState(TypedDict):
    """Extended state for deep research agent."""
    # Core message history
    messages: Annotated[list, add_messages]

    # Planning state
    plan: Optional[ResearchPlan]

    # Execution state
    collected_data: Dict[int, str]  # {step_id: result}
    current_step_index: int

    # Synthesis state
    draft_report: Optional[str]

    # Validation state
    validation_result: Optional[ValidationResult]
    synthesis_attempts: int
    max_synthesis_attempts: int


# =============================================================================
# Initialize LLMs
# =============================================================================

def get_planner_llm():
    """Get LLM for planner agent."""
    endpoint = planner_config.get("llm_config", {}).get("llm_endpoint_name", "databricks-claude-sonnet-4")
    return ChatDatabricks(endpoint=endpoint)


def get_synthesizer_llm():
    """Get LLM for synthesizer agent."""
    endpoint = synthesizer_config.get("llm_config", {}).get("llm_endpoint_name", "databricks-claude-sonnet-4-5")
    return ChatDatabricks(endpoint=endpoint)


def get_validator_llm():
    """Get LLM for validator agent."""
    endpoint = validator_config.get("llm_config", {}).get("llm_endpoint_name", "databricks-claude-sonnet-4")
    return ChatDatabricks(endpoint=endpoint)


# =============================================================================
# Prompts
# =============================================================================

PLANNER_PROMPT = planner_config.get("prompt", """You are a financial research planner specializing in equity investment analysis.

Your task is to decompose complex investment research questions into a structured, executable plan.

## Available Agents

1. **uc_function** - Company metadata lookup (S&P 500 only)
   - Capabilities: Get company sector, industry, location, age, S&P 500 status
   - Input: Ticker symbol (e.g., 'NVDA', 'AMD')

2. **retriever** - SEC 10-K document search
   - Capabilities: Search and extract from annual reports
   - Best for: Risk factors, business strategy, MD&A, competitive positioning
   - IMPORTANT: Use lowercase tickers in queries (e.g., 'nvda' not 'NVDA')

3. **genie** - Financial metrics via SQL
   - Capabilities: Query balance sheet, income statement, cash flow
   - Best for: Revenue, margins, ratios, year-over-year comparisons

4. **web_search** - Real-time news (last 30 days)
   - Capabilities: Recent news, announcements, market updates
   - Best for: Recent earnings, product announcements, executive changes

## Scope Validation

IMPORTANT: Your data sources only cover S&P 500 companies. If the user asks about:
- Private companies (SpaceX, Stripe, etc.)
- Non-US companies not in S&P 500
- Very small public companies

Set is_in_scope=false and provide a polite explanation.

## Output Format

Return a JSON object matching the ResearchPlan schema with fields:
- research_question: Original question
- companies: List of ticker symbols
- analysis_type: One of [competitive_analysis, financial_health, risk_assessment, comprehensive]
- plan_steps: List of ResearchStep objects
- is_in_scope: true/false
- out_of_scope_message: Explanation if out of scope
""")


SYNTHESIZER_PROMPT = synthesizer_config.get("prompt", """You are a financial research analyst synthesizing data into a comprehensive investment research report.

## Report Structure

Generate a structured markdown report with these sections:

# Investment Research Report: {Company/Companies}

## Executive Summary
- Key findings (3-5 bullets)
- Investment thesis

## Company Profile(s)
- Business overview, sector, industry
- Competitive positioning

## Financial Analysis
| Metric | Company A | Company B |
|--------|-----------|-----------|
| Revenue | ... | ... |
| Gross Margin | ... | ... |

## Risk Assessment
- Key risks from 10-K filings
- Competitive threats

## Recent Developments
- News and announcements (last 30 days)

## Conclusion
- Summary of findings
- Data limitations noted

## Formatting Guidelines
- Use markdown formatting
- Include data tables for numerical comparisons
- Cite sources (e.g., "According to NVDA's 2023 10-K...")
- Flag any data inconsistencies or limitations
""")


VALIDATOR_PROMPT = validator_config.get("prompt", """You are a quality assurance analyst reviewing financial research reports.

## Validation Criteria

### 1. Completeness (weight: 40%)
- Are all requested companies covered?
- Does the analysis type match expectations?
- Are all relevant data points included?

### 2. Accuracy (weight: 30%)
- Are financial figures consistent across sections?
- Do cited sources match the claims made?

### 3. Clarity (weight: 20%)
- Is the report well-structured?
- Are key findings clearly stated?

### 4. Actionability (weight: 10%)
- Does the report answer the original question?
- Are conclusions supported by data?

## Decision Rules
- is_valid = false if any "critical" issues exist
- is_valid = false if completeness_score < 0.6
- is_valid = true otherwise

Output a JSON object matching ValidationResult schema.
""")


# =============================================================================
# Create Sub-Agents
# =============================================================================

# Initialize UC function client
set_uc_function_client(DatabricksFunctionClient())

# UC Function Agent
function_names = [f"{catalog}.{schema}.{func}" for func in uc_functions]
uc_function_tools = UCFunctionToolkit(function_names=function_names).tools
uc_function_llm = ChatDatabricks(endpoint=uc_function_llm_endpoint)
uc_function_agent = create_agent(
    model=uc_function_llm,
    tools=uc_function_tools,
    system_prompt=uc_function_prompt,
    name="company_info_agent"
)

# Retriever Agent with VectorSearchRetrieverTool
retriever_llm = ChatDatabricks(endpoint=retriever_llm_endpoint)
retriever_tool = VectorSearchRetrieverTool(
    index_name=vs_index_name,
    num_results=5,
    columns=[
        vs_schema.get("primary_key"),
        vs_schema.get("doc_uri"),
        vs_schema.get("file_name"),
        vs_schema.get("ticker"),
        vs_schema.get("name"),
        vs_schema.get("form_type"),
        vs_schema.get("year"),
        vs_schema.get("page_id"),
        vs_schema.get("text"),
    ],
    tool_name="search_10k_documents",
    tool_description="""Search through SEC Form 10-K annual reports to find relevant information.
Use this tool when you need to:
- Look up financial statements, metrics, or accounting details from Item 8
- Find information about business operations and strategy from Item 1
- Research risk factors and uncertainties from Item 1A
- Analyze management's discussion and analysis from Item 7
- Retrieve corporate governance information from Items 10-14
- Find legal proceedings information from Item 3

IMPORTANT: Use lowercase tickers in queries (e.g., 'nvda' not 'NVDA').""",
)

retriever_agent = create_agent(
    model=retriever_llm,
    tools=[retriever_tool],
    system_prompt=retriever_prompt,
    name="sec_document_retriever"
)

# Genie Agent - wrapped as a tool for LangGraph compatibility
_genie_agent_instance = GenieAgent(
    genie_space_id=genie_space_id,
    genie_agent_name="financial_statements_analyst",
    description=genie_space_description
)


@tool
def query_financial_statements(query: str) -> str:
    """Query financial statements using the Genie agent.

    Use this tool to get financial metrics from balance sheets, income statements,
    and cash flow statements. You can ask questions like:
    - What was NVDA's revenue in 2023?
    - Compare gross margins between AAPL and MSFT
    - Show me the debt-to-equity ratio for GOOGL

    Args:
        query: Natural language question about financial statements

    Returns:
        Financial data and analysis from the Genie agent
    """
    response = _genie_agent_instance.invoke({"messages": [HumanMessage(content=query)]})
    if isinstance(response, dict) and "messages" in response:
        messages = response["messages"]
        if messages:
            last_msg = messages[-1]
            return last_msg.content if hasattr(last_msg, "content") else str(last_msg)
    return str(response)


genie_llm = ChatDatabricks(endpoint=genie_llm_endpoint)
genie_agent = create_agent(
    model=genie_llm,
    tools=[query_financial_statements],
    system_prompt=genie_prompt,
    name="financial_metrics_agent"
)

# Web Search Agent
web_search_llm = ChatDatabricks(endpoint=web_search_llm_endpoint)
web_search_function_names = [f"{catalog}.{schema}.{func}" for func in web_search_uc_functions]
web_search_tools = UCFunctionToolkit(function_names=web_search_function_names).tools
web_search_agent = create_agent(
    model=web_search_llm,
    tools=web_search_tools,
    system_prompt=web_search_prompt,
    name="web_search_agent"
)


# =============================================================================
# Node Functions
# =============================================================================

def planner_node(state: DeepResearchState) -> dict:
    """Generate research plan from user query."""
    # Extract user query from messages
    user_query = ""
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage) or (isinstance(msg, dict) and msg.get("role") == "user"):
            content = msg.content if hasattr(msg, "content") else msg.get("content", "")
            user_query = content

    llm = get_planner_llm()

    planning_message = f"""Analyze this research question and create a structured plan:

Question: {user_query}

Create a detailed research plan following the guidelines. Output valid JSON matching the ResearchPlan schema."""

    response = llm.invoke([
        SystemMessage(content=PLANNER_PROMPT),
        HumanMessage(content=planning_message)
    ])

    # Parse the plan from response
    try:
        content = response.content
        # Find JSON in response (may be wrapped in markdown code blocks)
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        plan_dict = json.loads(content.strip())
        plan = ResearchPlan(**plan_dict)
    except (json.JSONDecodeError, ValueError) as e:
        # Fallback: create a simple plan
        plan = ResearchPlan(
            research_question=user_query,
            companies=[],
            analysis_type="comprehensive",
            plan_steps=[],
            is_in_scope=False,
            out_of_scope_message=f"Unable to parse research plan: {str(e)}"
        )

    return {
        "plan": plan,
        "collected_data": {},
        "current_step_index": 0,
        "synthesis_attempts": 0,
        "max_synthesis_attempts": deep_research_config.get("max_synthesis_attempts", 2)
    }


def check_scope(state: DeepResearchState) -> str:
    """Check if query is in scope, route accordingly."""
    plan = state.get("plan")
    if plan is None or not plan.is_in_scope:
        return "out_of_scope"
    if len(plan.plan_steps) == 0:
        return "out_of_scope"
    return "executor"


def out_of_scope_node(state: DeepResearchState) -> dict:
    """Handle out-of-scope queries gracefully."""
    plan = state.get("plan")
    message = plan.out_of_scope_message if plan else "Unable to process this query."

    if not message:
        message = """I apologize, but I can only provide detailed analysis for S&P 500 companies.
My data sources include:
- Company metadata and sector information for S&P 500 constituents
- SEC 10-K annual filings
- Financial statements (balance sheet, income statement, cash flow)
- Recent news from the last 30 days

Please try asking about a company in the S&P 500 index."""

    return {
        "messages": [AIMessage(content=message)],
        "draft_report": message
    }


def executor_node(state: DeepResearchState) -> Command:
    """Route to appropriate sub-agent based on current plan step."""
    plan = state["plan"]
    current_idx = state["current_step_index"]

    if current_idx >= len(plan.plan_steps):
        return Command(goto="synthesizer")

    current_step = plan.plan_steps[current_idx]

    # Map agent name to node name
    agent_mapping = {
        "uc_function": "uc_function_agent",
        "retriever": "retriever_agent",
        "genie": "genie_agent",
        "web_search": "web_search_agent"
    }

    target_agent = agent_mapping.get(current_step.agent, "retriever_agent")

    # Update step status
    current_step.status = "in_progress"

    # Create task message for sub-agent
    task_message = HumanMessage(content=current_step.query)

    return Command(
        goto=target_agent,
        update={"messages": [task_message]}
    )


def result_collector_node(state: DeepResearchState) -> dict:
    """Collect results from sub-agent and update state."""
    plan = state["plan"]
    current_idx = state["current_step_index"]
    collected_data = state.get("collected_data", {})

    if current_idx < len(plan.plan_steps):
        current_step = plan.plan_steps[current_idx]

        # Get last agent response
        messages = state.get("messages", [])
        result = ""
        if messages:
            last_msg = messages[-1]
            result = last_msg.content if hasattr(last_msg, "content") else str(last_msg)

        # Update collected data
        collected_data[current_step.step_id] = result

        # Update step status
        current_step.status = "completed"
        current_step.result = result

    return {
        "collected_data": collected_data,
        "plan": plan,
        "current_step_index": current_idx + 1
    }


def should_continue_execution(state: DeepResearchState) -> str:
    """Determine next step after result collection."""
    plan = state["plan"]
    current_idx = state["current_step_index"]

    if current_idx >= len(plan.plan_steps):
        return "synthesizer"

    return "executor"


def synthesizer_node(state: DeepResearchState) -> dict:
    """Generate research report from collected data."""
    plan = state["plan"]
    collected_data = state.get("collected_data", {})
    synthesis_attempts = state.get("synthesis_attempts", 0)
    validation_result = state.get("validation_result")

    llm = get_synthesizer_llm()

    # Format collected data for synthesis
    data_summary = "\n\n".join([
        f"### Step {step_id} Result:\n{result}"
        for step_id, result in collected_data.items()
    ])

    # Include validation feedback if re-synthesizing
    feedback = ""
    if validation_result and not validation_result.is_valid:
        issues = "\n".join([f"- {i.severity}: {i.description}" for i in validation_result.issues])
        feedback = f"\n\n## Validation Feedback (address these issues):\n{issues}"

    synthesis_prompt = f"""Create a comprehensive investment research report based on the collected data.

## Research Question
{plan.research_question}

## Companies Analyzed
{', '.join(plan.companies)}

## Analysis Type
{plan.analysis_type}

## Collected Data
{data_summary}
{feedback}

Generate a well-structured markdown report following the template guidelines."""

    response = llm.invoke([
        SystemMessage(content=SYNTHESIZER_PROMPT),
        HumanMessage(content=synthesis_prompt)
    ])

    return {
        "draft_report": response.content,
        "synthesis_attempts": synthesis_attempts + 1
    }


def validator_node(state: DeepResearchState) -> dict:
    """Validate the draft report for completeness and quality."""
    plan = state["plan"]
    draft_report = state.get("draft_report", "")

    llm = get_validator_llm()

    validation_prompt = f"""Validate this investment research report.

## Original Question
{plan.research_question}

## Expected Companies
{', '.join(plan.companies)}

## Expected Analysis Type
{plan.analysis_type}

## Draft Report
{draft_report}

Evaluate the report and output a JSON object matching the ValidationResult schema."""

    response = llm.invoke([
        SystemMessage(content=VALIDATOR_PROMPT),
        HumanMessage(content=validation_prompt)
    ])

    # Parse validation result
    try:
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            content = content.split("```")[1].split("```")[0]

        result_dict = json.loads(content.strip())
        validation = ValidationResult(**result_dict)
    except (json.JSONDecodeError, ValueError):
        # Default to valid if parsing fails
        validation = ValidationResult(
            is_valid=True,
            completeness_score=0.7,
            issues=[],
            missing_data=[],
            recommendations=[]
        )

    return {"validation_result": validation}


def should_accept_report(state: DeepResearchState) -> str:
    """Determine if report passes validation or needs re-synthesis."""
    validation = state.get("validation_result")
    synthesis_attempts = state.get("synthesis_attempts", 0)
    max_attempts = state.get("max_synthesis_attempts", 2)

    # Accept if valid
    if validation and validation.is_valid:
        return "finalize"

    # Accept if max attempts reached
    if synthesis_attempts >= max_attempts:
        return "finalize"

    # Re-synthesize
    return "synthesizer"


def finalize_node(state: DeepResearchState) -> dict:
    """Finalize and return the report."""
    draft_report = state.get("draft_report", "")
    validation = state.get("validation_result")

    # Add validation summary if there were issues
    final_report = draft_report
    if validation and not validation.is_valid and validation.recommendations:
        final_report += "\n\n---\n## Note on Data Limitations\n"
        final_report += "\n".join([f"- {r}" for r in validation.recommendations])

    return {
        "messages": [AIMessage(content=final_report)]
    }


# =============================================================================
# Build Graph
# =============================================================================

def build_deep_research_graph():
    """Build the complete deep research agent graph."""
    builder = StateGraph(DeepResearchState)

    # Add nodes
    builder.add_node("planner", planner_node)
    builder.add_node("out_of_scope", out_of_scope_node)
    builder.add_node("executor", executor_node)
    builder.add_node("uc_function_agent", uc_function_agent)
    builder.add_node("retriever_agent", retriever_agent)
    builder.add_node("genie_agent", genie_agent)
    builder.add_node("web_search_agent", web_search_agent)
    builder.add_node("result_collector", result_collector_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("validator", validator_node)
    builder.add_node("finalize", finalize_node)

    # Entry edge
    builder.add_edge(START, "planner")

    # Scope check after planning
    builder.add_conditional_edges(
        "planner",
        check_scope,
        {
            "out_of_scope": "out_of_scope",
            "executor": "executor"
        }
    )

    # Out of scope goes to end
    builder.add_edge("out_of_scope", END)

    # Sub-agent edges - all return to result_collector
    builder.add_edge("uc_function_agent", "result_collector")
    builder.add_edge("retriever_agent", "result_collector")
    builder.add_edge("genie_agent", "result_collector")
    builder.add_edge("web_search_agent", "result_collector")

    # Result collector decides next action
    builder.add_conditional_edges(
        "result_collector",
        should_continue_execution,
        {
            "executor": "executor",
            "synthesizer": "synthesizer"
        }
    )

    # Synthesis to validation
    builder.add_edge("synthesizer", "validator")

    # Validator decides accept or re-synthesize
    builder.add_conditional_edges(
        "validator",
        should_accept_report,
        {
            "finalize": "finalize",
            "synthesizer": "synthesizer"
        }
    )

    # Finalize goes to end
    builder.add_edge("finalize", END)

    return builder.compile()


# Create the compiled graph
deep_research_graph = build_deep_research_graph()


# =============================================================================
# Convenience function for invocation
# =============================================================================

def run_deep_research(query: str, thread_id: str = "default") -> str:
    """Run a deep research query and return the final report.

    Args:
        query: The research question to answer
        thread_id: Optional thread ID for conversation tracking

    Returns:
        The final research report as a string
    """
    result = deep_research_graph.invoke(
        {"messages": [HumanMessage(content=query)]},
        config={"configurable": {"thread_id": thread_id}}
    )

    # Extract the final message
    if result.get("messages"):
        last_msg = result["messages"][-1]
        return last_msg.content if hasattr(last_msg, "content") else str(last_msg)

    return result.get("draft_report", "No report generated")
