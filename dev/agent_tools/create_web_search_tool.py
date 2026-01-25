# Databricks notebook source
# MAGIC %md
# MAGIC # Create a Web Search Tool with Tavily API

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

# COMMAND ----------
import yaml

with open('../../configs/langgraph_agent_config.yaml', 'r') as file:
    config = yaml.safe_load(file)

#load global configs
databricks_config = config['databricks_config']

#load uc configs
catalog = databricks_config['catalog']
schema = databricks_config['schema']

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Setup UC Connection
# COMMAND ----------
spark.sql("DROP CONNECTION IF EXISTS tavily_api;")

UC_connection_query = """
CREATE CONNECTION tavily_api
TYPE HTTP
OPTIONS (
  host 'https://api.tavily.com',
  port '443',
  base_path '/',
  bearer_token secret('LLM_tokens_qyu', 'tavily')
);
"""

spark.sql(UC_connection_query)

# COMMAND ----------
create_uc_function_web_search = f"""
CREATE OR REPLACE FUNCTION {catalog}.{schema}.search_web_tavily(query STRING)
RETURNS STRING
LANGUAGE SQL
RETURN (
    http_request(
        conn => 'tavily_api',
        method => 'POST',
        path => '/search',
        json => to_json(named_struct(
            'query', query,
            'search_depth', 'advanced',
            'include_answser', true,
            'include_raw_content', false,
            'days', 30,
            'max_results', 5
        ))
    )
);
"""
spark.sql(create_uc_function_web_search)

# COMMAND ----------
# MAGIC %md
# MAGIC ## Test the Web Search Tool
# COMMAND ----------
spark.sql(f"SELECT {catalog}.{schema}.search_web_tavily('What is the latest news about NVIDIA?')").show(truncate=False)
# COMMAND ----------
