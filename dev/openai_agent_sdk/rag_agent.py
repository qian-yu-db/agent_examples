from databricks_openai import VectorSearchRetrieverTool
from agents import Agent, ModelSettings, function_tool
import json
import yaml
import logging

# Set up module logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

with open("../../configs/openai_agent_config.yaml", "r") as f:
    config = yaml.safe_load(f)
    logger.debug("Configuration loaded successfully")

# Extract Databricks configuration
databricks_config = config.get("databricks_config")
catalog = databricks_config.get("catalog")
schema = databricks_config.get("schema")
logger.info(f"Using catalog: {catalog}, schema: {schema}")

# Extract vector search configuration
rag_agent_config = config.get("rag_agent_config")
index_name = rag_agent_config.get("index_name")
prompt = rag_agent_config.get("prompt")
llm_config = rag_agent_config.get("llm_config")
llm_endpoint_name = llm_config.get("llm_endpoint_name")
llm_parameters = llm_config.get("llm_parameters", {})
temperature = llm_parameters.get("temperature", 0.0)
max_tokens = llm_parameters.get("max_tokens", 2000)
logger.info(f"Using index name: {index_name}")

# Initialize the retriever tool
vs_tool = VectorSearchRetrieverTool(
  index_name=f"{catalog}.{schema}.{index_name}",
  num_results=5,
  query_type="HYBRID",
  tool_name="sec_documents_retriever",
  tool_description="Search SEC financial documents (10-K filings) by company, ticker, year, and form type" ,
  columns=["chunk_id", "file_name", "ticker", "company_name", "form_type", "year", "page_id", "page_content"],
)

# self-querying search function
@function_tool
def search_sec_documents(
    query: str,
    ticker: str = None,
    company_name: str = None,
    form_type: str = None,
    year: int = None
) -> str:
    """
    Search SEC financial documents with automatic metadata filtering.
    
    Args:
        query: The semantic search query (e.g., "revenue growth", "risk factors")
        ticker: Filter by stock ticker symbol (e.g., "AAPL", "MSFT")
        company_name: Filter by company name (e.g., "Apple Inc", "Microsoft")
        form_type: Filter by SEC form type (e.g., "10-K", "10-Q")
        year: Filter by specific year
    
    Returns:
        JSON string with search results including content and metadata
    """
    # Build filters dictionary for Databricks Vector Search
    filters = []
    
    if ticker:
        filters.append({"key": "ticker", "value": ticker})
    
    if company_name:
        filters.append({"key": "company_name LIKE", "value": f"%{company_name}%"})
    
    if form_type:
        filters.append({"key": "form_type", "value": form_type})

    if year:
        filters.append({"key": "year", "value": year})
    
    # Execute the search
    try:
        results = vs_tool.execute(
            query=query,
            filters=filters if filters else None
        )
        
        # Format results for better readability
        formatted_results = []
        for doc in results:
            formatted_results.append({
                "content": doc.get("page_content", "")[:500] + "...",  # Truncate for display
                "metadata": {
                    "chunk_id": doc.get("chunk_id"),
                    "file_name": doc.get("file_name"),
                    "ticker": doc.get("ticker"),
                    "company_name": doc.get("company_name"),
                    "form_type": doc.get("form_type"),
                    "year": doc.get("year"),
                    "page_id": doc.get("page_id")
                }
            })
        
        return json.dumps({
            "status": "success",
            "num_results": len(formatted_results),
            "results": formatted_results
        }, indent=2)
    
    except Exception as e:
        return json.dumps({
            "status": "error",
            "error": str(e)
        }, indent=2)


# Create the agent with the self-query tool
agent_settings = ModelSettings(
    temperature=temperature,
    max_tokens=max_tokens,
)

rag_agent = Agent(
    name="SEC Financial Document Search Agent",
    instructions=prompt,
    tools=[search_sec_documents],
    model=llm_endpoint_name,
    model_settings=agent_settings
)

