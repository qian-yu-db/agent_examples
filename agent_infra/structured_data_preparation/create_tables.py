# Databricks notebook source
# MAGIC %md
# MAGIC # Create Tables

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

with open('./config/structured_data_prep_config.yaml', 'r') as file:
    config = yaml.safe_load(file)

#load global configs
databricks_config = config['databricks_config']

#load uc configs
catalog = databricks_config['catalog']
schema = databricks_config['schema']
financial_data_volume = databricks_config['financial_data_volume']
financial_data_volume_path = f"/Volumes/{catalog}/{schema}/{financial_data_volume}"

print(f"Catalog: {catalog}")
print(f"Schema: {schema}")
print(f"Financial Data Volume: {financial_data_volume}")
print(f"Financial Data Volume Path: {financial_data_volume_path}")

# COMMAND ----------

fileinfo = dbutils.fs.ls(financial_data_volume_path)
paths = [file.path for file in fileinfo]
num_of_files = len([path for path in paths if path.endswith('.parquet')]) 
print(f"Total num of financial data files: {num_of_files}")

# COMMAND ----------

for path in paths:
    table_name = path.split('/')[-1].replace('.parquet', '')
    df = spark.read.parquet(path)
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.{schema}.{table_name}")
    print(f"Successfully wrote {table_name} to {catalog}.{schema}.{table_name}")

# COMMAND ----------

spark.table(f"{catalog}.{schema}.balance_sheets").show(5)
spark.table(f"{catalog}.{schema}.income_statements").show(5)
spark.table(f"{catalog}.{schema}.cashflow").show(5)

# COMMAND ----------
