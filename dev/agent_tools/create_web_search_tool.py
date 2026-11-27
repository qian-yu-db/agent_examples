# Databricks notebook source
# MAGIC %md
# MAGIC # Create a Web Search Tool with Tavily API

# COMMAND ----------
import sys
import os
from pathlib import Path

# Add project root to sys.path for imports
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.utils.workspace_config import load_workspace_config, get_spark_session, get_workspace_client

config = load_workspace_config()
spark = get_spark_session(config)
w = get_workspace_client(config)
dbutils = w.dbutils

# COMMAND ----------

catalog = config["catalog"]
schema = config["schema"]
connection_name = config["tavily"]["connection_name"]
secret_scope = config["tavily"]["secret_scope"]
secret_key = config["tavily"]["secret_key"]

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Setup UC Connection
# COMMAND ----------
spark.sql(f"DROP CONNECTION IF EXISTS {connection_name};")

UC_connection_query = f"""
CREATE CONNECTION {connection_name}
TYPE HTTP
OPTIONS (
  host 'https://api.tavily.com',
  port '443',
  base_path '/',
  bearer_token secret('{secret_scope}', '{secret_key}')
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
        conn => '{connection_name}',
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
