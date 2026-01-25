# Databricks notebook source
# MAGIC %md
# MAGIC # OpenAI Agent SDK Driver

# COMMAND ----------
%load_ext autoreload
%autoreload 2
# COMMAND ----------
# Add parent directory to path if not installed as package

import sys
import os
from pathlib import Path

# Add the parent directory to sys.path to enable imports
project_root = Path(__file__).parent.parent if '__file__' in globals() else Path.cwd().parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Now import from src.utils
from src.utils.dev_utils import is_running_in_databricks
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

if not is_running_in_databricks():
    print("Running in local IDE - setting up Databricks Connect")
    from databricks.connect import DatabricksSession

    # Clear conflicting environment variables
    for env_var in ['DATABRICKS_AUTH_TYPE', 'DATABRICKS_METADATA_SERVICE_URL', 'DATABRICKS_SERVERLESS_COMPUTE_ID']:
        os.environ.pop(env_var, None)

    # Connect using profile - update with your profile name
    profile = "DEFAULT"
    os.environ['DATABRICKS_CONFIG_PROFILE'] = profile
    spark = DatabricksSession.builder.profile(profile).getOrCreate()
    print(f"Connected to Databricks using profile: {profile}")

    # Setup worksplace client
    dbutils = w.dbutils

else:
    print("Running in Databricks workspace")
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.getOrCreate()
# COMMAND ----------

from databricks_openai import AsyncDatabricksOpenAI
import mlflow
from agents import Agent, Runner, function_tool, set_default_openai_api, set_default_openai_client
from agents.tracing import set_trace_processors

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")

set_default_openai_client(AsyncDatabricksOpenAI())
set_default_openai_api("chat_completions")
set_trace_processors([])  # only use mlflow for trace processing
mlflow.openai.autolog()

# COMMAND ----------
from src.openai_agent_sdk.uc_function_agent import uc_function_agent, UCContext
from unitycatalog.ai.core.databricks import DatabricksFunctionClient
from agents import Runner

mlflow.set_experiment("/Workspace/Users/q.yu@databricks.com/mlflow_experiments/openai_sdk_test")

client = DatabricksFunctionClient()
uc_context = UCContext(client=client)

# COMMAND ----------
# MAGIC %md
# MAGIC ## Test UC Function Agent
# COMMAND ----------

question = "What industry is appl in?"
with mlflow.start_run(run_name="uc_function_agent_test"):
    result = await Runner.run(uc_function_agent, 
                              question, 
                              context=uc_context)

# COMMAND ----------
# MAGIC %md
# MAGIC ## Test RAG Agent
# COMMAND ----------
from src.openai_agent_sdk.rag_agent import rag_agent

question = "What is the revenue of Apple in 2023?"
with mlflow.start_run(run_name="rag_agent_test"):
    result = await Runner.run(rag_agent, 
                              question) 
# COMMAND ----------
