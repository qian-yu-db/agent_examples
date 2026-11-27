# Databricks notebook source
# MAGIC %md
# MAGIC # Streaming Pipeline: SEC Document Ingestion
# MAGIC
# MAGIC Auto Loader detects new PDF files in the UC Volume and processes them
# MAGIC end-to-end: parse → quality filter → gold table → Vector Search (CONTINUOUS sync).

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
import json

# Define widgets for job parameters
dbutils.widgets.text("catalog", "fins_genai", "Catalog")
dbutils.widgets.text("schema", "agents", "Schema")
dbutils.widgets.text("document_volume", "sec_docs", "Document Volume")
dbutils.widgets.text("table_prefix", "sec_docs", "Table Prefix")

# Get widget values
catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
volume = dbutils.widgets.get("document_volume")
table_prefix = dbutils.widgets.get("table_prefix")

volume_path = f"/Volumes/{catalog}/{schema}/{volume}"

# Load config file
config_path = Path(__file__).parent / "../configs/unstructured_data_prep_config.yaml" if '__file__' in globals() else Path("../configs/unstructured_data_prep_config.yaml")
with open(config_path, 'r') as file:
    config = yaml.safe_load(file)

# Transformation config (document parsing)
transformation_config = config['transformation_config']
llm_endpoint_name = transformation_config['llm_endpoint_name']
llm_prompt = transformation_config['prompt']

# Quality filter config
chunk_quality_classify_config = config['chunk_quality_classify_config']
quality_filter_llm_endpoint = chunk_quality_classify_config['quality_classify_llm_config']['llm_endpoint_name']
quality_filter_llm_prompt = chunk_quality_classify_config['quality_classify_llm_config']['prompt']

# Vector search config
vector_search_config = config['vector_search_config']
embedding_model = vector_search_config['embedding_model']
vector_search_endpoint = vector_search_config['vector_search_endpoint']

# Streaming config
streaming_config = config['streaming_config']
vs_pipeline_type = streaming_config['vs_pipeline_type']
checkpoint_sub_path = streaming_config['checkpoint_sub_path']

# Workspace host for building clickable doc_uri
workspace_host = w.config.host.rstrip('/')

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")
print(f"Volume: {volume}")
print(f"Volume path: {volume_path}")
print(f"Table prefix: {table_prefix}")
print(f"Workspace host: {workspace_host}")
print(f"VS pipeline type: {vs_pipeline_type}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Pipeline Configuration
# COMMAND ----------

pipeline_config = {
    "raw_files_table": f"{catalog}.{schema}.{table_prefix}_raw_files",
    "parsed_content_table": f"{catalog}.{schema}.{table_prefix}_parsed_content",
    "quality_scored_content_table": f"{catalog}.{schema}.{table_prefix}_quality_scored_content",
    "quality_filtered_content_table": f"{catalog}.{schema}.{table_prefix}_quality_filtered_content",
    "gold_content_table": f"{catalog}.{schema}.{table_prefix}_gold_content",
    "vs_index_name": f"{catalog}.{schema}.{table_prefix}_gold_content_vs_index",
}

checkpoint_volume = f"{table_prefix}_checkpoints"
checkpoint_volume_path = f"/Volumes/{catalog}/{schema}/{checkpoint_volume}"
checkpoint_path = f"{checkpoint_volume_path}/{checkpoint_sub_path}"

print(json.dumps(pipeline_config, indent=4))
print(f"Checkpoint path: {checkpoint_path}")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Pre-create Tables
# COMMAND ----------

spark.sql(f"CREATE SCHEMA IF NOT EXISTS {catalog}.{schema}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{volume}")
spark.sql(f"CREATE VOLUME IF NOT EXISTS {catalog}.{schema}.{checkpoint_volume}")

# Raw files table
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {pipeline_config['raw_files_table']} (
        path STRING,
        file_name STRING,
        ticker STRING,
        company_name STRING,
        form_type STRING,
        year STRING,
        parsed VARIANT
    )
""")

# Parsed content table (page-level)
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {pipeline_config['parsed_content_table']} (
        path STRING,
        file_name STRING,
        ticker STRING,
        company_name STRING,
        form_type STRING,
        year STRING,
        page_id INT,
        page_content STRING
    )
""")

# Quality scored content table
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {pipeline_config['quality_scored_content_table']} (
        path STRING,
        file_name STRING,
        ticker STRING,
        company_name STRING,
        form_type STRING,
        year STRING,
        page_id INT,
        page_content STRING,
        quality_score INT
    )
""")

# Quality filtered content table
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {pipeline_config['quality_filtered_content_table']} (
        path STRING,
        file_name STRING,
        ticker STRING,
        company_name STRING,
        form_type STRING,
        year STRING,
        page_id INT,
        page_content STRING,
        quality_score INT
    )
""")

# Gold content table with Change Data Feed enabled
spark.sql(f"""
    CREATE TABLE IF NOT EXISTS {pipeline_config['gold_content_table']} (
        chunk_id STRING,
        path STRING,
        doc_uri STRING,
        file_name STRING,
        ticker STRING,
        company_name STRING,
        form_type STRING,
        year STRING,
        page_id INT,
        page_content STRING
    )
""")
spark.sql(f"ALTER TABLE {pipeline_config['gold_content_table']} SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

print("All tables pre-created successfully.")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Create Vector Search Index (CONTINUOUS)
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

def wait_for_index_to_be_ready(vsc, vs_endpoint_name, index_name):
    """Waits for a Databricks Vector Search index to reach the 'ONLINE' state."""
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
                print(f"Waiting for index to be ready... {index_status} - pipeline url:{url}")
            time.sleep(10)
        else:
            raise Exception(
                f"Error with the index - this shouldn't happen. "
                f"Please delete it and re-run: vsc.delete_index('{index_name}', '{vs_endpoint_name}')\n"
                f"Index details: {idx}"
            )
    raise Exception(f"Timeout, your index isn't ready yet: {vsc.get_index(index_name, vs_endpoint_name)}")

if not index_exists(client, pipeline_config['vs_index_name']):
    print(f"Creating {vs_pipeline_type} vector search index: {pipeline_config['vs_index_name']}")
    client.create_delta_sync_index(
        endpoint_name=vector_search_endpoint,
        source_table_name=pipeline_config['gold_content_table'],
        index_name=pipeline_config['vs_index_name'],
        pipeline_type=vs_pipeline_type,
        primary_key="chunk_id",
        embedding_source_column="page_content",
        embedding_model_endpoint_name=embedding_model
    )
    wait_for_index_to_be_ready(client, vector_search_endpoint, pipeline_config['vs_index_name'])
    print("Vector search index created and ready.")
else:
    print(f"Vector search index {pipeline_config['vs_index_name']} already exists.")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Define foreachBatch Processing Function
# COMMAND ----------

def process_batch(batch_df, batch_id):
    """Process each micro-batch of new files through the full pipeline."""
    if batch_df.isEmpty():
        return

    num_files = batch_df.count()
    print(f"--- Batch {batch_id}: Processing {num_files} new file(s) ---")

    # Register the micro-batch as a temp view
    batch_df.createOrReplaceTempView("new_files_batch")

    # ---------------------------------------------------------------
    # Step 1: Parse documents with ai_parse_document
    # Materialize via MERGE to avoid re-evaluating AI functions downstream
    # ---------------------------------------------------------------
    spark.sql(f"""
        MERGE INTO {pipeline_config['raw_files_table']} target
        USING (
            SELECT
                path,
                regexp_extract(path, r'([^/]+)$', 1) as file_name,
                split(file_name, '-')[0] as ticker,
                ai_query('{llm_endpoint_name}', CONCAT('{llm_prompt}', ticker)) as company_name,
                split(file_name, '-')[1] as form_type,
                regexp_replace(split(file_name, '-')[2], r'\\.pdf', '') as year,
                ai_parse_document(content, map('version', '2.0', 'descriptionElementTypes', '*')) as parsed
            FROM new_files_batch
        ) source
        ON target.path = source.path
        WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"  Step 1: Parsed {num_files} file(s) → raw_files")

    # ---------------------------------------------------------------
    # Step 2: Explode to page-level content (read from materialized raw_files)
    # ---------------------------------------------------------------
    # Read back only the files from this batch (already materialized, no AI re-calls)
    batch_df.select("path").createOrReplaceTempView("batch_paths")

    spark.sql(f"""
        MERGE INTO {pipeline_config['parsed_content_table']} target
        USING (
            WITH elements AS (
                SELECT
                    path, file_name, ticker, company_name, form_type, year,
                    cast(items:id as int) as element_id,
                    cast(items:type as string) as type,
                    cast(items:bbox[0]:page_id as int) as page_id,
                    CASE
                        WHEN cast(items:type as string) = 'figure' THEN cast(items:description as string)
                        ELSE cast(items:content as string)
                    END as content
                FROM (
                    SELECT
                        r.path, r.file_name, r.ticker, r.company_name, r.form_type, r.year,
                        posexplode(try_cast(r.parsed:document:elements AS ARRAY<VARIANT>)) AS (idx, items)
                    FROM {pipeline_config['raw_files_table']} r
                    INNER JOIN batch_paths b ON r.path = b.path
                    WHERE
                        r.parsed:document:elements IS NOT NULL
                        AND CAST(r.parsed:error_status AS STRING) IS NULL
                )
                WHERE cast(items:type as string) NOT IN ('page_number', 'page_header', 'page_footer')
            )
            SELECT
                path, file_name, ticker, company_name, form_type, year, page_id,
                concat_ws('\\n\\n', collect_list(content)) AS page_content
            FROM (
                SELECT * FROM elements ORDER BY file_name, page_id, element_id
            )
            GROUP BY path, file_name, ticker, company_name, form_type, year, page_id
        ) source
        ON target.path = source.path AND target.page_id = source.page_id
        WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"  Step 2: Extracted pages → parsed_content")

    # ---------------------------------------------------------------
    # Step 3: Quality scoring with ai_query
    # Read from materialized parsed_content, score, and MERGE in one step
    # ---------------------------------------------------------------
    spark.sql(f"""
        MERGE INTO {pipeline_config['quality_scored_content_table']} target
        USING (
            SELECT
                *,
                COALESCE(try_cast(ai_query('{quality_filter_llm_endpoint}',
                    CONCAT('{quality_filter_llm_prompt}', page_content)) as int), 0) as quality_score
            FROM {pipeline_config['parsed_content_table']} p
            WHERE p.path IN (SELECT path FROM batch_paths)
        ) source
        ON target.path = source.path AND target.page_id = source.page_id
        WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"  Step 3: Quality scored pages → quality_scored_content")

    # ---------------------------------------------------------------
    # Step 4: Filter to quality content (read from materialized scored table)
    # Also filter out pages with trivial content (< 50 chars, e.g. lone page numbers)
    # ---------------------------------------------------------------
    spark.sql(f"""
        MERGE INTO {pipeline_config['quality_filtered_content_table']} target
        USING (
            SELECT * FROM {pipeline_config['quality_scored_content_table']}
            WHERE path IN (SELECT path FROM batch_paths)
              AND quality_score = 1
              AND length(trim(page_content)) >= 50
        ) source
        ON target.path = source.path AND target.page_id = source.page_id
        WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"  Step 4: Filtered quality pages → quality_filtered_content")

    # ---------------------------------------------------------------
    # Step 5: Write to gold table with deterministic chunk_id and doc_uri
    # ---------------------------------------------------------------
    spark.sql(f"""
        MERGE INTO {pipeline_config['gold_content_table']} target
        USING (
            SELECT
                md5(concat(path, '-', cast(page_id as string))) as chunk_id,
                path,
                concat('{workspace_host}', '/api/2.0/fs/files', path, '#page=', cast(page_id as string)) as doc_uri,
                file_name,
                ticker,
                company_name,
                form_type,
                year,
                page_id,
                page_content
            FROM {pipeline_config['quality_filtered_content_table']}
            WHERE path IN (SELECT path FROM batch_paths)
        ) source
        ON target.chunk_id = source.chunk_id
        WHEN NOT MATCHED THEN INSERT *
    """)
    print(f"  Step 5: Wrote gold chunks → gold_content")

    # ---------------------------------------------------------------
    # Step 6: Trigger vector search index sync
    # ---------------------------------------------------------------
    if vs_pipeline_type == "TRIGGERED":
        index = client.get_index(index_name=pipeline_config['vs_index_name'])
        index.sync()
        print(f"  Step 6: Triggered VS index sync")

    print(f"--- Batch {batch_id}: Complete ---")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Start Streaming Pipeline
# COMMAND ----------

print(f"Starting Auto Loader stream from: {volume_path}")
print(f"Checkpoint location: {checkpoint_path}")

stream = (
    spark.readStream
    .format("cloudFiles")
    .option("cloudFiles.format", "binaryFile")
    .option("cloudFiles.schemaLocation", checkpoint_volume_path + "/_schema")
    .option("pathGlobFilter", "*.pdf")
    .load(volume_path)
)

query = (
    stream.writeStream
    .foreachBatch(process_batch)
    .option("checkpointLocation", checkpoint_path)
    .trigger(availableNow=True)
    .start()
)

print("Streaming pipeline started. Processing all available files...")
query.awaitTermination()
print("Streaming pipeline completed. All available files processed.")

# COMMAND ----------
