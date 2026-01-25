# Databricks notebook source
# MAGIC %md
# MAGIC # Create UC Functions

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

import yaml

with open('../../configs/data_prep_config.yaml', 'r') as file:
    config = yaml.safe_load(file)

#load global configs
databricks_config = config['databricks_config']

#load uc configs
catalog = databricks_config['catalog']
schema = databricks_config['schema']

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")

# COMMAND ----------

function_names = [f"{catalog}.{schema}.search_company_information_by_stock_ticker",
                  f"{catalog}.{schema}.search_company_information_by_sector_group"]

create_uc_function_search_by_ticker = f"""
-- Create a SQL function that searches for company information by stock ticker symbol in sp500 company entities
CREATE OR REPLACE FUNCTION {function_names[0]} (
    ticker_symbol STRING COMMENT 'stock ticker symbol'
)
RETURNS TABLE
COMMENT 'Returns company information by stock ticker symbol from sp500 company entities'
RETURN
SELECT
    security,
    gics_sector,
    sector_group,
    gics_sub_industry,
    city,
    state,
    country,
    date_added,
    company_age
FROM {catalog}.{schema}.sp500_company_entities
WHERE symbol = ticker_symbol
;
"""

create_uc_function_search_by_sector_group = f"""
-- Create a SQL function that searches for company information by sector group in sp500 company entities
CREATE OR REPLACE FUNCTION {function_names[1]} (
    input_sector_group STRING COMMENT 'sector group such as Industrial, Healthcare, Finance etc'
)
RETURNS TABLE
COMMENT 'Returns company information by stock ticker symbol from sp500 company entities'
RETURN
SELECT
    symbol,
    security,
    gics_sector,
    gics_sub_industry,
    city,
    state,
    country,
    date_added,
    company_age
FROM {catalog}.{schema}.sp500_company_entities
WHERE sector_group = input_sector_group
;
"""

# COMMAND ----------
from unitycatalog.ai.core.databricks import DatabricksFunctionClient

client = DatabricksFunctionClient()
function_list = client.list_functions(catalog=catalog, schema=schema)
existing_functions = {f"{catalog}.{schema}.{f.name}" for f in function_list}
print(f"Existing functions: {existing_functions}")


# COMMAND ----------
if not set(function_names).issubset(existing_functions):
    print(f"Creating functions: {function_names}")
    spark.sql(create_uc_function_search_by_ticker)
    spark.sql(create_uc_function_search_by_sector_group)
    print(f"Successfully created functions: {function_names}")
else:
    print(f"Functions already exist: {function_names}")
