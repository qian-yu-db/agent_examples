# Databricks notebook source
# MAGIC %md
# MAGIC # Create UC Functions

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
