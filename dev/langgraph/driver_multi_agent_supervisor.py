# Databricks notebook source
# MAGIC %md
# MAGIC # Langgraph Supervisor Agent Driver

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
from src.langgraph.multi_agent_supervisor import multi_agent_supervisor_workflow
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

# COMMAND ----------
import mlflow

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment("/Workspace/Users/q.yu@databricks.com/mlflow_experiments/langgraph_agent_test")
mlflow.langchain.autolog()

# COMMAND ----------
from src.langgraph.multi_agent_supervisor import  multi_agent_supervisor
from langgraph.checkpoint.memory import InMemorySaver


agent = multi_agent_supervisor.compile()

# COMMAND ----------

# Plot the supervisor workflow graph
from IPython.display import Image, display

display(Image(agent.get_graph().draw_mermaid_png()))

# COMMAND ----------
message = {
  "messages": [
    {
      "role": "user",
      "content": "What is Apple revenue growth in 2025 compare to the prior years?"
    }
  ]
}

with mlflow.start_run(run_name="supervisor_agent_run"):
    result = agent.invoke(message)

# COMMAND ----------
# display markdown result
from IPython.display import Markdown

display(Markdown(result["messages"][-1].content))
# COMMAND ----------
