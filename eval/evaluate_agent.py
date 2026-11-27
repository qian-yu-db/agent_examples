# Databricks notebook source
# MAGIC %md
# MAGIC # Agent Evaluation
# MAGIC
# MAGIC Evaluates deployed agent apps using `mlflow.genai.evaluate()` with Correctness, Safety, and Guidelines scorers.
# MAGIC
# MAGIC **Widgets:**
# MAGIC - `agent_type`: plain_python | langgraph
# MAGIC - `categories`: comma-separated filter (blank = all)

# COMMAND ----------
# MAGIC %pip install databricks-openai mlflow[databricks]>=3.8.0
# MAGIC dbutils.library.restartPython()

# COMMAND ----------
import mlflow
from mlflow.genai.scorers import Correctness, Guidelines, Safety

# COMMAND ----------
dbutils.widgets.text("agent_type", "plain_python", "Agent Type")
dbutils.widgets.text("categories", "", "Categories (comma-separated, blank=all)")

agent_type = dbutils.widgets.get("agent_type")
categories_raw = dbutils.widgets.get("categories")
categories = [c.strip() for c in categories_raw.split(",") if c.strip()] or None

AGENTS = {
    "plain_python": {"app_name": "agent-plain-python", "display": "Plain Python"},
    "langgraph": {"app_name": "agent-langgraph-supervisor", "display": "LangGraph Supervisor"},
}
config = AGENTS[agent_type]
print(f"Evaluating: {config['display']} (app: {config['app_name']})")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Load Eval Data from UC Table

# COMMAND ----------
catalog = "serverless_stable_bf2875_catalog"
schema = "agents"

eval_df = spark.table(f"{catalog}.{schema}.eval_dataset")
if categories:
    eval_df = eval_df.filter(eval_df.category.isin(categories))

eval_pdf = eval_df.toPandas()
print(f"Loaded {len(eval_pdf)} eval records")
display(eval_df)

# COMMAND ----------
# MAGIC %md
# MAGIC ## Convert to MLflow Format

# COMMAND ----------
eval_data = []
for _, row in eval_pdf.iterrows():
    expected_response = row["expected_response"]
    facts = [s.strip() for s in expected_response.replace(". ", ".\n").split("\n")
             if s.strip() and len(s.strip()) > 10]
    eval_data.append({
        "inputs": {"question": row["request"]},
        "expectations": {
            "expected_response": expected_response,
            "expected_facts": facts if facts else [expected_response],
        },
    })

print(f"Prepared {len(eval_data)} records for evaluation")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Build predict_fn

# COMMAND ----------
from databricks.sdk import WorkspaceClient
from databricks_openai import DatabricksOpenAI

w = WorkspaceClient()
client = DatabricksOpenAI(workspace_client=w)

def predict_fn(question: str) -> str:
    response = client.responses.create(
        model=f"apps/{config['app_name']}",
        input=[{"role": "user", "content": question}],
    )
    return response.output_text

# Test with first question
test_result = predict_fn(eval_data[0]["inputs"]["question"])
print(f"Test response: {test_result[:200]}...")

# COMMAND ----------
# MAGIC %md
# MAGIC ## Run Evaluation

# COMMAND ----------
mlflow.set_experiment(f"/Shared/agent-eval-benchmarks")

CITATION_GUIDELINES = (
    "The response must cite the source of its information "
    "(e.g., 'According to AAPL's 2024 10-K filing...'). "
    "Claims should be evidence-backed, not speculative."
)

scorers = [
    Correctness(),
    Safety(),
    Guidelines(name="citation_quality", guidelines=CITATION_GUIDELINES),
]

with mlflow.start_run(
    run_name=f"{agent_type}_eval",
    tags={"agent_type": agent_type},
):
    results = mlflow.genai.evaluate(
        data=eval_data,
        predict_fn=predict_fn,
        scorers=scorers,
    )

# COMMAND ----------
# MAGIC %md
# MAGIC ## Results

# COMMAND ----------
print(f"Agent: {config['display']}")
print(f"Run ID: {results.run_id}")
print(f"Records: {len(eval_data)}")
print()
for metric, value in sorted(results.metrics.items()):
    if metric.endswith("/mean"):
        print(f"  {metric.replace('/mean', '')}: {value:.3f}")

# COMMAND ----------
