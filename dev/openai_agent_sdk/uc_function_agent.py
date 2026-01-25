# Unity Catalog Function Agent for S&P 500 Company Information
import yaml
import json
from dataclasses import dataclass
from typing import List

from agents import Agent, FunctionTool, RunContextWrapper, ModelSettings
from unitycatalog.ai.core.databricks import DatabricksFunctionClient
from unitycatalog.ai.openai.toolkit import UCFunctionToolkit
import logging

# Set up module logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


with open("../../configs/openai_agent_config.yaml", "r") as f:
    config = yaml.safe_load(f)
    logger.debug("Configuration loaded successfully")

# Extract Databricks configuration
databricks_config = config.get("databricks_config")
catalog = databricks_config.get("catalog")
schema = databricks_config.get("schema")
logger.info(f"Using catalog: {catalog}, schema: {schema}")

# Extract UC function agent configuration
uc_function_agent_config = config.get("uc_function_agent_config")
uc_function_names = uc_function_agent_config.get("uc_functions")
llm_config = uc_function_agent_config.get("llm_config")
prompt = uc_function_agent_config.get("prompt", "")
llm_endpoint_name = llm_config.get("llm_endpoint_name")
llm_parameters = llm_config.get("llm_parameters", {})
temperature = llm_parameters.get("temperature", 0.0)
max_tokens = llm_parameters.get("max_tokens", 2000)


# Define context to hold the UC client
@dataclass
class UCContext:
    client: DatabricksFunctionClient


def create_uc_tool(func_name: str) -> FunctionTool:
    toolkit = UCFunctionToolkit(function_names=[func_name])
    uc_tool_def = toolkit.tools[0]
    
    async def invoke(ctx: RunContextWrapper[UCContext], args: str) -> str:
        arguments = json.loads(args)
        result = ctx.context.client.execute_function(func_name, arguments)
        return str(result.value)
    
    return FunctionTool(
        name=uc_tool_def["function"]["name"],
        description=uc_tool_def["function"]["description"],
        params_json_schema=uc_tool_def["function"]["parameters"],
        on_invoke_tool=invoke,
    )

tools = [
    create_uc_tool(f"{catalog}.{schema}.{uc_function_names[0]}"),
    create_uc_tool(f"{catalog}.{schema}.{uc_function_names[1]}"),
]


# Create the agent
agent_settings = ModelSettings(
    temperature=temperature,
    max_tokens=max_tokens,
)

uc_function_agent = Agent[UCContext](
    name="S&P 500 Company Entity Information Agent",
    instructions=prompt,
    tools=tools,
    model=llm_endpoint_name,
    model_settings=agent_settings,
)
logger.info("UC Function Agent created successfully!")
logger.info(f"Agent configured with tools: {tools}")