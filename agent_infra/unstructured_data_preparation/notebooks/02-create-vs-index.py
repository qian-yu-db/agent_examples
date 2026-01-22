# Databricks notebook source
# MAGIC %md
# MAGIC # Enrich Content Table with metadata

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
print(f"Workspace host: {w.config.host}")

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

# Load config file for vector search settings (relative to notebooks folder)
config_path = Path(__file__).parent / "../configs/unstructured_data_prep_config.yaml" if '__file__' in globals() else Path("../configs/unstructured_data_prep_config.yaml")
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)

# Load vector search configs (from config file)
vector_search_config = config['vector_search_config']
embedding_model = vector_search_config['embedding_model']
vector_search_endpoint = vector_search_config['vector_search_endpoint']

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")
print(f"table_prefix: {table_prefix}")
print(f"rebuild_tables: {rebuild_tables}")
print(f"embedding_model: {embedding_model}")
print(f"vector_search_endpoint: {vector_search_endpoint}")

# COMMAND ----------
import json

pipeline_config = {
    "quality_filtered_content_table_name": f"{catalog}.{schema}.{table_prefix}_quality_filtered_content",
    "gold_content_data_table_name": f"{catalog}.{schema}.{table_prefix}_gold_content",
    "gold_content_data_vs_index_name": f"{catalog}.{schema}.{table_prefix}_gold_content_vs_index"
}

print(json.dumps(pipeline_config, indent=4))


# COMMAND ----------
from databricks.vector_search.client import VectorSearchClient
import time

client = VectorSearchClient(
    workspace_url=w.config.host,
    personal_access_token=w.config.token
)

def index_exists(client, index_name):
    """Check if a vector search index exists."""
    try:
        client.get_index(index_name=index_name)
        return True
    except Exception:
        return False

def table_exists(spark, table_name):
    """Check if a table exists."""
    try:
        spark.sql(f"DESCRIBE TABLE {table_name}")
        return True
    except Exception:
        return False

def wait_for_index_to_be_ready(vsc, vs_endpoint_name, index_name):
    """
    Waits for a Databricks Vector Search index to reach the 'ONLINE' state.
    """
    for i in range(180):
        idx = vsc.get_index(vs_endpoint_name, index_name).describe()
        index_status = idx.get('status', idx.get('index_status', {}))
        status = index_status.get('detailed_state', index_status.get('status', 'UNKNOWN')).upper()
        url = index_status.get('index_url', index_status.get('url', 'UNKNOWN'))
        if "ONLINE" in status:
            return
        if "UNKNOWN" in status:
            print(f"Can't get the status - will assume index is ready {idx} - url: {url}")
            return
        elif "PROVISIONING" in status:
            if i % 40 == 0:
                print(f"Waiting for index to be ready, this can take a few min... {index_status} - pipeline url:{url}")
            time.sleep(10)
        else:
            raise Exception(
                f"Error with the index - this shouldn't happen. DLT pipeline might have been killed.\n"
                f"Please delete it and re-run the previous cell: vsc.delete_index('{index_name}', '{vs_endpoint_name}')\n"
                f"Index details: {idx}"
            )
    raise Exception(
        f"Timeout, your index isn't ready yet: {vsc.get_index(index_name, vs_endpoint_name)}"
    )

# COMMAND ----------
# MAGIC %md
# MAGIC ## Delete existing resources if rebuild_tables is True
# COMMAND ----------

if rebuild_tables:
    # Delete vector search index first (before dropping table)
    if index_exists(client, pipeline_config['gold_content_data_vs_index_name']):
        print(f"Deleting existing index: {pipeline_config['gold_content_data_vs_index_name']}")
        client.delete_index(index_name=pipeline_config['gold_content_data_vs_index_name'])
        print(f"Index deleted successfully.")
        # Wait for index deletion to complete
        time.sleep(10)

    # Drop table
    spark.sql(f"DROP TABLE IF EXISTS {pipeline_config['gold_content_data_table_name']}")
    print(f"Dropped table: {pipeline_config['gold_content_data_table_name']}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Create Gold Content Table
# COMMAND ----------

if table_exists(spark, pipeline_config['gold_content_data_table_name']):
    print(f"Table {pipeline_config['gold_content_data_table_name']} already exists. Skipping creation.")
else:
    print(f"Creating table: {pipeline_config['gold_content_data_table_name']}")
    generate_summarizations_sql_script = f"""
    CREATE TABLE {pipeline_config['gold_content_data_table_name']} AS
    SELECT
      uuid() as chunk_id,
      *
      except (quality_score)
    from {pipeline_config['quality_filtered_content_table_name']}
    """
    spark.sql(generate_summarizations_sql_script)
    spark.sql(f"ALTER TABLE {pipeline_config['gold_content_data_table_name']} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")
    print(f"Table created successfully.")

spark.table(pipeline_config['gold_content_data_table_name']).show(5)

# COMMAND ----------
# MAGIC %md
# MAGIC ## Create Vector Search Index
# COMMAND ----------

if index_exists(client, pipeline_config['gold_content_data_vs_index_name']):
    print(f"Index {pipeline_config['gold_content_data_vs_index_name']} already exists. Skipping creation.")
else:
    print(f"Creating index: {pipeline_config['gold_content_data_vs_index_name']}")
    index = client.create_delta_sync_index(
        endpoint_name=vector_search_endpoint,
        source_table_name=pipeline_config['gold_content_data_table_name'],
        index_name=pipeline_config['gold_content_data_vs_index_name'],
        pipeline_type="TRIGGERED",
        primary_key="chunk_id",
        embedding_source_column="page_content",
        embedding_model_endpoint_name=embedding_model
    )
    print(f"Index creation initiated.")

wait_for_index_to_be_ready(client,
                           vector_search_endpoint,
                           pipeline_config['gold_content_data_vs_index_name'])
# COMMAND ----------
