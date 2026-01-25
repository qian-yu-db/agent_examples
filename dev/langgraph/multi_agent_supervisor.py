from databricks_langchain import ChatDatabricks
from databricks_langchain import VectorSearchRetrieverTool
from databricks_langchain.genie import GenieAgent
from src.langgraph.utils.self_query_retriever import load_self_querying_retriever
from langchain.agents import create_agent
from langgraph_supervisor import create_supervisor, create_handoff_tool
from databricks_langchain.uc_ai import (
  DatabricksFunctionClient,
  UCFunctionToolkit,
  set_uc_function_client,
)
from mlflow.models import ModelConfig

#--------------------------------
# Load agent configuration
#--------------------------------
# Databricks config
import os
config_path = os.path.join(os.path.dirname(__file__), "../../configs/langgraph_agent_config.yaml")
cfg = ModelConfig(development_config=config_path)
catalog = cfg.get("databricks_config").get("catalog")
schema = cfg.get("databricks_config").get("schema")

# UC function agent
uc_functions = cfg.get("uc_function_agent_config").get("uc_functions")
uc_function_llm_endpoint = cfg.get("uc_function_agent_config").get("llm_config").get("llm_endpoint_name")
uc_function_llm_parameters = cfg.get("uc_function_agent_config").get("llm_config").get("llm_parameters")
uc_function_prompt = cfg.get("uc_function_agent_config").get("prompt")

# retriever agent
retriever_agent_config = cfg.get("retriever_agent_config")
vs_endpoint_name = retriever_agent_config.get("vs_endpoint_name")
vs_index_name = f"{catalog}.{schema}.{retriever_agent_config.get("vs_index_name")}"
vs_schema = retriever_agent_config.get("vs_schema")
retriever_llm_endpoint = retriever_agent_config.get("llm_config").get("llm_endpoint_name")
retriever_llm_parameters = retriever_agent_config.get("llm_config").get("llm_parameters")
retriever_prompt = retriever_agent_config.get("prompt")

# Genie agent
genie_agent_config = cfg.get("genie_agent_config")
genie_space_id = genie_agent_config.get("genie_space_id")
genie_llm_endpoint = genie_agent_config.get("llm_config").get("llm_endpoint_name")
genie_llm_parameters = genie_agent_config.get("llm_config").get("llm_parameters")
genie_prompt = genie_agent_config.get("prompt")
genie_space_description = genie_agent_config.get("genie_space_description")

# Web search agent
web_search_agent_config = cfg.get("web_search_agent_config")
web_search_uc_functions = web_search_agent_config.get("uc_functions")
web_search_llm_endpoint = web_search_agent_config.get("llm_config").get("llm_endpoint_name")
web_search_llm_parameters = web_search_agent_config.get("llm_config").get("llm_parameters")
web_search_prompt = web_search_agent_config.get("prompt")

# Supervisor agent
supervisor_agent_config = cfg.get("supervisor_agent_config")
supervisor_llm_endpoint = supervisor_agent_config.get("llm_config").get("llm_endpoint_name")
supervisor_llm_parameters = supervisor_agent_config.get("llm_config").get("llm_parameters")
supervisor_prompt = supervisor_agent_config.get("prompt")

#--------------------------------------
# Create agents
#--------------------------------------
# Create a UC function tool-calling agent
set_uc_function_client(DatabricksFunctionClient())
function_names = [f"{catalog}.{schema}.{func}" for func in uc_functions]
uc_function_tools = UCFunctionToolkit(function_names=function_names).tools

uc_function_llm = ChatDatabricks(endpoint=uc_function_llm_endpoint)

uc_function_agent = create_agent(
  model=uc_function_llm,
  tools=uc_function_tools,
  system_prompt=uc_function_prompt,
  name="company_info_agent"
)

# Create retriever agents
retriever_llm = ChatDatabricks(endpoint=retriever_llm_endpoint)

# Basic retriever agent using VectorSearchRetrieverTool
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
    tool_name="search_10k_documents_simple",
    tool_description="Use this tool to search for SEC Form 10-K annual reports to find relevant information.",
)

# Basic retriever agent
retriever_agent_basic = create_agent(
    model=retriever_llm,
    tools=[retriever_tool],
    system_prompt=retriever_prompt,
    name="retriever_agent_basic"
)


# load self-querying retriever (now fixed for LangChain version compatibility)
retriever_self_querying = load_self_querying_retriever(
    model=retriever_llm,
    vs_index_name=vs_index_name,
    vs_schema=vs_schema,
    vs_endpoint_name=vs_endpoint_name
)

# Self-querying retriever agent
retriever_agent_self_querying = create_agent(
    model=retriever_llm,
    tools=[retriever_self_querying.as_tool(
      name="search_10k_documents",
      description="""Search through SEC Form 10-K annual reports to find relevant information.
      Use this tool when you need to:
      - Look up financial statements, metrics, or accounting details from Item 8
      - Find information about business operations and strategy from Item 1
      - Research risk factors and uncertainties from Item 1A
      - Analyze management's discussion and analysis from Item 7
      - Retrieve corporate governance information from Items 10-14
      - Find legal proceedings information from Item 3

      This tool searches through indexed 10-K documents and returns the most relevant text chunks
      along with metadata including company name, ticker, year, and page number. The tool works
      best with specific queries about financial metrics, business risks, strategic initiatives,
      or other topics covered in annual reports. Always provide context about what specific
      information you're looking for to get the best results."""
  )],
  system_prompt=retriever_prompt,
  name="sec_document_retriever"
)

# Create genie agent
genie_agent = GenieAgent(
  genie_space_id=genie_space_id,
  genie_agent_name="financial_statements_analyst",
  description=genie_space_description
)

# Export genie config for deep research agent
__all__ = [
    'uc_function_agent',
    'retriever_agent_basic',
    'retriever_agent_self_querying',
    'genie_agent',
    'web_search_agent',
    'catalog',
    'schema',
    'genie_llm_endpoint',
    'genie_prompt',
]

# Create web search agent
web_search_llm = ChatDatabricks(endpoint=web_search_llm_endpoint)
web_search_function_names = [f"{catalog}.{schema}.{func}" for func in web_search_uc_functions]
web_search_uc_function_tools = UCFunctionToolkit(function_names=web_search_function_names).tools
web_search_agent = create_agent(
    model=web_search_llm,
    tools=web_search_uc_function_tools,
    system_prompt=web_search_prompt,
    name="web_search_agent"
)

# Create multi-agent supervisor workflow
supervisor_llm = ChatDatabricks(endpoint=supervisor_llm_endpoint)
multi_agent_supervisor = create_supervisor(
    agents=[uc_function_agent, retriever_agent_self_querying, genie_agent, web_search_agent],
    prompt=supervisor_prompt,
    model=supervisor_llm,
    output_mode="last_message"
)