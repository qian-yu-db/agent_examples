# Databricks notebook source
# MAGIC %md
# MAGIC # Data Preparation Setup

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
# MAGIC %md
# MAGIC ## Load Configuration
# COMMAND ----------
import yaml
from pathlib import Path

# Define widgets for job parameters
dbutils.widgets.text("catalog", "fins_genai", "Catalog")
dbutils.widgets.text("schema", "agents", "Schema")
dbutils.widgets.text("document_volume", "sec_docs", "Document Volume")
dbutils.widgets.text("table_prefix", "sec_docs", "Table Prefix")
dbutils.widgets.text("rebuild_tables", "True", "Rebuild Tables")

# Get widget values
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume = dbutils.widgets.get("document_volume")
table_prefix = dbutils.widgets.get("table_prefix")
rebuild_tables = dbutils.widgets.get("rebuild_tables").lower() == "true"

volume_path = f"/Volumes/{catalog}/{schema}/{volume}"

# Load config file for LLM settings (relative to notebooks folder)
config_path = Path(__file__).parent / "../configs/unstructured_data_prep_config.yaml" if '__file__' in globals() else Path("../configs/unstructured_data_prep_config.yaml")
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)

# Load transformation config (LLM settings from config file)
transformation_config = config['transformation_config']
llm_endpoint_name = transformation_config['llm_endpoint_name']
llm_prompt = transformation_config['prompt']

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")
print(f"Volume: {volume}")
print(f"volume_path: {volume_path}")
print(f"table_prefix: {table_prefix}")
print(f"rebuild_tables: {rebuild_tables}")
print(f"llm_endpoint_name: {llm_endpoint_name}")

# COMMAND ----------
import json

pipeline_config = {
    "source_path": volume_path,
    "raw_files_table_name": f"{catalog}.{schema}.{table_prefix}_raw_files",
    "parsed_content_table_name": f"{catalog}.{schema}.{table_prefix}_parsed_content",
}

print(json.dumps(pipeline_config, indent=4))


# COMMAND ----------

def table_exists(spark, table_name):
    """Check if a table exists."""
    try:
        spark.sql(f"DESCRIBE TABLE {table_name}")
        return True
    except Exception:
        return False

try:
  spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
  spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{volume}")
except Exception as e:
  print(f"Failed to create schema: {schema} or volume: {volume} with exception: {e}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Delete existing tables if rebuild_tables is True
# COMMAND ----------

if rebuild_tables:
    spark.sql(f"DROP TABLE IF EXISTS {pipeline_config['raw_files_table_name']}")
    spark.sql(f"DROP TABLE IF EXISTS {pipeline_config['parsed_content_table_name']}")
    print("Dropped existing tables for rebuild.")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Load and parse pdf SEC documents use `ai_parse_document` function
# COMMAND ----------

if table_exists(spark, pipeline_config['raw_files_table_name']):
    print(f"Table {pipeline_config['raw_files_table_name']} already exists. Skipping creation.")
else:
    fileinfo = dbutils.fs.ls(volume_path)
    paths = [file.path for file in fileinfo]
    num_of_files = len([path for path in paths if path.endswith('.pdf')])
    print(f"Total num of files: {num_of_files}")

    partitionCount = num_of_files if int(num_of_files) <= 25 else '25'

    parse_sql_script = f"""
    CREATE TABLE {pipeline_config['raw_files_table_name']} AS
    WITH files as (
      SELECT
        path,
        content
      FROM
        READ_FILES('{pipeline_config['source_path']}/*.{{pdf,jpg,jpeg,png}}', format => 'binaryFile')
      ORDER BY path ASC
    ),
    repartitioned_files AS (
      SELECT *
      FROM files
      -- Force Spark to split into partitions
      DISTRIBUTE BY crc32(path) % INT({partitionCount})
    )
    SELECT
      path,
      regexp_extract(path, r'([^/]+)$', 1) as file_name,
      split(file_name, '-')[0] as ticker,
      ai_query('{llm_endpoint_name}', CONCAT('{llm_prompt}', ticker)) as company_name,
      split(file_name, '-')[1] as form_type,
      regexp_replace(split(file_name, '-')[2], r'\\.pdf', '') as year,
      ai_parse_document(content, map('version', '2.0', 'descriptionElementTypes', '*')) as parsed
    FROM repartitioned_files
    """
    spark.sql(parse_sql_script)
    print(f"Table {pipeline_config['raw_files_table_name']} created successfully.")

spark.table(pipeline_config['raw_files_table_name']).show(5)

# COMMAND ----------
# MAGIC %md
# MAGIC ## Create parsed content table and split by pages
# COMMAND ----------

if table_exists(spark, pipeline_config['parsed_content_table_name']):
    print(f"Table {pipeline_config['parsed_content_table_name']} already exists. Skipping creation.")
else:
    content_sql_script = f"""
    CREATE TABLE {pipeline_config['parsed_content_table_name']} AS
    with elements as (
      select
        path,
        file_name,
        ticker,
        company_name,
        form_type,
        year,
        cast(items:id as int) as element_id,
        cast(items:type as string) as type,
        cast(items:bbox[0]:coord as ARRAY<INT>) as bbox,
        cast(items:bbox[0]:page_id as int) as page_id,
        CASE
          WHEN cast(items:type as string) = 'figure' THEN cast(items:description as string)
          ELSE cast(items:content as string)
        END as content,
        cast(items:description as string) as description
      from
      (
        SELECT
          path,
          file_name,
          ticker,
          company_name,
          form_type,
          year,
          posexplode(try_cast(parsed:document:elements AS ARRAY<VARIANT>)) AS (idx, items)
        FROM {pipeline_config['raw_files_table_name']}
        WHERE
          parsed:document:elements IS NOT NULL
          AND CAST(parsed:error_status AS STRING) IS NULL
      )
      where cast(items:type as string) NOT IN ('page_number', 'page_header', 'page_footer')
    )

    select
        path,
        file_name,
        ticker,
        company_name,
        form_type,
        year,
        page_id,
        concat_ws('\n\n', collect_list(content)) AS page_content
    from
    (
        select
            *
        from elements
        order by file_name, page_id, element_id
    )
    group by path, file_name, ticker, company_name, form_type, year, page_id
    """
    spark.sql(content_sql_script)
    print(f"Table {pipeline_config['parsed_content_table_name']} created successfully.")

spark.table(pipeline_config['parsed_content_table_name']).show(5)

# COMMAND ----------

print("Completed sec document parsing, content extraction, and page splitting")
print("Created tables:")
print(f"- {pipeline_config['raw_files_table_name']}")
print(f"- {pipeline_config['parsed_content_table_name']}")


# COMMAND ----------
