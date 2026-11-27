# Databricks notebook source
# MAGIC %md
# MAGIC # Page Content Quality Filter

# COMMAND ----------
# Setup for both local and Databricks environments
import sys
import os
from pathlib import Path

def is_running_in_databricks():
    """Detect if code is running in Databricks workspace."""
    return "DATABRICKS_RUNTIME_VERSION" in os.environ or "DB_IS_DRIVER" in os.environ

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
    spark = DatabricksSession.builder.profile(profile).getOrCreate()
    print(f"Connected to Databricks using profile: {profile}")

    # Setup workspace client
    dbutils = w.dbutils

else:
    print("Running in Databricks workspace")
    from pyspark.sql import SparkSession
    spark = SparkSession.builder.getOrCreate()

# COMMAND ----------
import yaml
from pathlib import Path

# Define widgets for job parameters
dbutils.widgets.text("catalog", "fins_genai", "Catalog")
dbutils.widgets.text("schema", "agents", "Schema")
dbutils.widgets.text("table_prefix", "sec_docs", "Table Prefix")
dbutils.widgets.text("rebuild_tables", "True", "Rebuild Tables")

# Get widget values
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
table_prefix = dbutils.widgets.get("table_prefix")
rebuild_tables = dbutils.widgets.get("rebuild_tables").lower() == "true"

# Load config file for LLM settings (relative to notebooks folder)
config_path = Path(__file__).parent / "../configs/unstructured_data_prep_config.yaml" if '__file__' in globals() else Path("../configs/unstructured_data_prep_config.yaml")
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)

# Load chunk quality filter configs (LLM settings from config file)
chunk_quality_classify_config = config['chunk_quality_classify_config']
quality_filter_llm_endpoint = chunk_quality_classify_config['quality_classify_llm_config']['llm_endpoint_name']
quality_filter_llm_prompt = chunk_quality_classify_config['quality_classify_llm_config']['prompt']

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")
print(f"table_prefix: {table_prefix}")
print(f"rebuild_tables: {rebuild_tables}")
print(f"quality_filter_llm_endpoint: {quality_filter_llm_endpoint}")

# COMMAND ----------

import json

def table_exists(spark, table_name):
    """Check if a table exists."""
    try:
        spark.sql(f"DESCRIBE TABLE {table_name}")
        return True
    except Exception:
        return False

pipeline_config = {
    "parsed_content_table_name": f"{catalog}.{schema}.{table_prefix}_parsed_content",
    "quality_scored_content_table_name": f"{catalog}.{schema}.{table_prefix}_quality_scored_content",
    "quality_filtered_content_table_name": f"{catalog}.{schema}.{table_prefix}_quality_filtered_content"
}

print(json.dumps(pipeline_config, indent=4))

# COMMAND ----------
# MAGIC %md
# MAGIC ## Delete existing tables if rebuild_tables is True
# COMMAND ----------

if rebuild_tables:
    spark.sql(f"DROP TABLE IF EXISTS {pipeline_config['quality_scored_content_table_name']}")
    spark.sql(f"DROP TABLE IF EXISTS {pipeline_config['quality_filtered_content_table_name']}")
    print("Dropped existing tables for rebuild.")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Quality Classify Content and Score
# COMMAND ----------

if table_exists(spark, pipeline_config['quality_scored_content_table_name']):
    print(f"Table {pipeline_config['quality_scored_content_table_name']} already exists. Skipping creation.")
else:
    quality_classify_sql_script = f"""
    CREATE TABLE {pipeline_config['quality_scored_content_table_name']} AS
    SELECT
      *,
      COALESCE(try_cast(ai_query('{quality_filter_llm_endpoint}', CONCAT('{quality_filter_llm_prompt}', page_content)) as int), 0) as quality_score
    from {pipeline_config['parsed_content_table_name']}
    """
    spark.sql(quality_classify_sql_script)
    print(f"Table {pipeline_config['quality_scored_content_table_name']} created successfully.")

df_quality_scored_content = spark.table(pipeline_config['quality_scored_content_table_name'])

# Count the distribution
distribution = (
    df_quality_scored_content.groupBy("quality_score")
        .count()
        .orderBy("quality_score")
)

distribution.show()

# COMMAND ----------
# MAGIC %md
# MAGIC ## Quality Filter Content
# COMMAND ----------

if table_exists(spark, pipeline_config['quality_filtered_content_table_name']):
    print(f"Table {pipeline_config['quality_filtered_content_table_name']} already exists. Skipping creation.")
else:
    quality_filter_sql_script = f"""
    CREATE TABLE {pipeline_config['quality_filtered_content_table_name']} AS
    SELECT
      *
    from {pipeline_config['quality_scored_content_table_name']}
    where quality_score = 1
    """
    spark.sql(quality_filter_sql_script)
    print(f"Table {pipeline_config['quality_filtered_content_table_name']} created successfully.")

num_quality_filtered_content = spark.table(pipeline_config['quality_filtered_content_table_name']).count()
print(f"Total number of quality filtered content: {num_quality_filtered_content}")

# COMMAND ----------

print("Completed page content quality filter")
print("Created tables:")
print(f"- {pipeline_config['quality_scored_content_table_name']}")
print(f"- {pipeline_config['quality_filtered_content_table_name']}")
# COMMAND ----------
