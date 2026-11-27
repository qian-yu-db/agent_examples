# Databricks notebook source
# MAGIC %md
# MAGIC # Create Tables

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
financial_data_volume = config["volumes"]["financial_data"]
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

# MAGIC %md
# MAGIC ## Load Eval Dataset

# COMMAND ----------

import pandas as pd

eval_tsv_path = os.path.join(str(project_root), "plain-python-agent-app", "eval_dataset.tsv")
eval_pdf = pd.read_csv(eval_tsv_path, sep="\t")
eval_df = spark.createDataFrame(eval_pdf)
eval_df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{catalog}.{schema}.eval_dataset")
print(f"Successfully wrote eval_dataset to {catalog}.{schema}.eval_dataset ({eval_df.count()} rows)")

# COMMAND ----------

spark.table(f"{catalog}.{schema}.eval_dataset").show(5, truncate=False)

# COMMAND ----------
