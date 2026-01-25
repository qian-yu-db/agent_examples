# Databricks notebook source
# MAGIC %md
# MAGIC # Deep Research Agent Driver
# MAGIC
# MAGIC This notebook tests the deep research agent for equity investment analysis.
# MAGIC The agent orchestrates multiple sub-agents (UC Function, Retriever, Genie, Web Search)
# MAGIC with planning, validation, and synthesis capabilities.

# COMMAND ----------
# %load_ext autoreload
# %autoreload 2

# COMMAND ----------
# Add parent directory to path if not installed as package

import sys
import os
from pathlib import Path

# Add the parent directory to sys.path to enable imports
project_root = Path(__file__).parent.parent.parent if '__file__' in globals() else Path.cwd().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Remove metadata-service related env vars for local development                                                                                    
for var in ['DATABRICKS_AUTH_TYPE', 'DATABRICKS_METADATA_SERVICE_URL', 'DATABRICKS_SERVERLESS_COMPUTE_ID']:                                         
    os.environ.pop(var, None)  

from databricks.sdk import WorkspaceClient

w = WorkspaceClient()

# COMMAND ----------
from dev.utils.dev_utils import is_running_in_databricks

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

    # Setup workspace client
    dbutils = w.dbutils

else:
    print("Running in Databricks workspace")

# COMMAND ----------
import mlflow

mlflow.set_tracking_uri("databricks")
mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment("/Workspace/Users/q.yu@databricks.com/mlflow_experiments/deep_research_agent_test")
mlflow.langchain.autolog()

# COMMAND ----------
# MAGIC %md
# MAGIC ## Test 1: Out-of-Scope Query (Private Company)
# MAGIC
# MAGIC Test that the agent correctly handles queries about non-S&P 500 companies.

# COMMAND ----------
from dev.langgraph.deep_research_agent import deep_research_graph
from IPython.display import Image, display

display(Image(agent.get_graph().draw_mermaid_png()))

# COMMAND ----------
# Test out-of-scope query
out_of_scope_message = {
    "messages": [
        {
            "role": "user",
            "content": "Analyze SpaceX's competitive position in the space launch industry."
        }
    ]
}

print("Testing out-of-scope query (SpaceX - private company)...")
with mlflow.start_run(run_name="deep_research_out_of_scope"):
    result = deep_research_graph.invoke(out_of_scope_message)

print("\n" + "=" * 80)
print("OUT-OF-SCOPE RESULT:")
print("=" * 80)
print(result["messages"][-1].content if result.get("messages") else result.get("draft_report", "No result"))

# COMMAND ----------
# MAGIC %md
# MAGIC ## Test 2: Single Company Analysis
# MAGIC
# MAGIC Test comprehensive analysis of a single S&P 500 company.

# COMMAND ----------
# Test single company analysis
single_company_message = {
    "messages": [
        {
            "role": "user",
            "content": "Provide a comprehensive analysis of NVIDIA including their business strategy, key risks, recent financial performance, and latest news."
        }
    ]
}

print("Testing single company analysis (NVIDIA)...")
with mlflow.start_run(run_name="deep_research_single_company"):
    result = deep_research_graph.invoke(single_company_message)

# COMMAND ----------
# Display markdown result
from IPython.display import Markdown, display

print("\n" + "=" * 80)
print("SINGLE COMPANY ANALYSIS RESULT:")
print("=" * 80)
if result.get("messages"):
    display(Markdown(result["messages"][-1].content))
else:
    display(Markdown(result.get("draft_report", "No result")))

# COMMAND ----------
# MAGIC %md
# MAGIC ## Test 3: Competitive Analysis (Multiple Companies)
# MAGIC
# MAGIC Test the full pipeline with a complex competitive analysis query.

# COMMAND ----------
# Test competitive analysis
competitive_message = {
    "messages": [
        {
            "role": "user",
            "content": """Analyze NVIDIA's competitive position in the AI chip market.
            Compare their financial performance to AMD, assess risks from their 10-K,
            and summarize recent news about their product roadmap."""
        }
    ]
}

print("Testing competitive analysis (NVIDIA vs AMD)...")
with mlflow.start_run(run_name="deep_research_competitive_analysis"):
    result = deep_research_graph.invoke(competitive_message)

# COMMAND ----------
# Display markdown result
print("\n" + "=" * 80)
print("COMPETITIVE ANALYSIS RESULT:")
print("=" * 80)
if result.get("messages"):
    display(Markdown(result["messages"][-1].content))
else:
    display(Markdown(result.get("draft_report", "No result")))

# COMMAND ----------
# MAGIC %md
# MAGIC ## Test 4: Financial Health Analysis
# MAGIC
# MAGIC Test financial health focused analysis.

# COMMAND ----------
# Test financial health analysis
financial_message = {
    "messages": [
        {
            "role": "user",
            "content": "Assess Apple's financial health. Include revenue trends, profitability metrics, debt levels, and cash flow analysis from their latest 10-K."
        }
    ]
}

print("Testing financial health analysis (Apple)...")
with mlflow.start_run(run_name="deep_research_financial_health"):
    result = deep_research_graph.invoke(financial_message)

# COMMAND ----------
# Display markdown result
print("\n" + "=" * 80)
print("FINANCIAL HEALTH ANALYSIS RESULT:")
print("=" * 80)
if result.get("messages"):
    display(Markdown(result["messages"][-1].content))
else:
    display(Markdown(result.get("draft_report", "No result")))

# COMMAND ----------
# MAGIC %md
# MAGIC ## Inspect Graph State (Debug)
# MAGIC
# MAGIC For debugging, you can inspect the intermediate state of the graph.

# COMMAND ----------
# Debug: Inspect full state
def run_with_debug(message):
    """Run graph with debug output for intermediate states."""
    print("Starting deep research agent...")
    print(f"Query: {message['messages'][0]['content']}")
    print("-" * 80)

    # Stream events to see intermediate states
    for event in deep_research_graph.stream(message, stream_mode="values"):
        if "plan" in event and event["plan"]:
            plan = event["plan"]
            print(f"\n📋 PLAN GENERATED:")
            print(f"   Research Question: {plan.research_question}")
            print(f"   Companies: {plan.companies}")
            print(f"   Analysis Type: {plan.analysis_type}")
            print(f"   In Scope: {plan.is_in_scope}")
            print(f"   Steps: {len(plan.plan_steps)}")
            for step in plan.plan_steps:
                print(f"      - Step {step.step_id}: {step.agent} | {step.description}")

        if "current_step_index" in event:
            print(f"\n🔄 Current Step Index: {event['current_step_index']}")

        if "collected_data" in event and event["collected_data"]:
            print(f"\n📊 Collected Data Keys: {list(event['collected_data'].keys())}")

        if "validation_result" in event and event["validation_result"]:
            val = event["validation_result"]
            print(f"\n✅ VALIDATION:")
            print(f"   Valid: {val.is_valid}")
            print(f"   Completeness: {val.completeness_score:.2f}")
            if val.issues:
                for issue in val.issues:
                    print(f"   - {issue.severity}: {issue.description}")

    return event

# Uncomment to run debug mode
# debug_message = {
#     "messages": [{"role": "user", "content": "What are the main risks facing Microsoft?"}]
# }
# result = run_with_debug(debug_message)

# COMMAND ----------
# MAGIC %md
# MAGIC ## Summary
# MAGIC
# MAGIC The deep research agent successfully:
# MAGIC 1. Validates scope (S&P 500 only)
# MAGIC 2. Creates structured research plans
# MAGIC 3. Orchestrates multiple sub-agents
# MAGIC 4. Synthesizes comprehensive markdown reports
# MAGIC 5. Validates report quality with re-synthesis if needed
