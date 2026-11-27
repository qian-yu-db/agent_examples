"""
Self-Query Retriever for SEC 10-K Documents

This module provides a self-querying retriever that converts natural language queries
into structured metadata filters for vector search. It automatically extracts company
names, tickers, and years from user queries.

IMPORTANT: The vector index stores ticker symbols in LOWERCASE (e.g., 'aapl', not 'AAPL').
All examples and prompts are configured to generate lowercase tickers.
"""

import os

from databricks.vector_search.client import VectorSearchClient
from langchain_community.vectorstores import DatabricksVectorSearch
from langchain_core.language_models import BaseLanguageModel
from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_classic.chains.query_constructor.base import load_query_constructor_runnable
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_community.query_constructors.databricks_vector_search import DatabricksVectorSearchTranslator


def load_self_querying_retriever(
    model: BaseLanguageModel, vs_index_name: str, vs_schema: dict, vs_endpoint_name: str,
    workspace_url: str = None, token: str = None
) -> SelfQueryRetriever:
    """
    Load a self-querying retriever for SEC 10K documents.

    Args:
        model: LLM model to use for query construction
        vs_index_name: Full vector search index name (catalog.schema.index)
        vs_schema: Vector search schema configuration mapping
        vs_endpoint_name: Vector search endpoint name
        workspace_url: Optional Databricks workspace URL
        token: Optional access token for authentication

    Returns:
        SelfQueryRetriever: self-querying retriever
    """
    # Define metadata fields for filtering
    metadata_field_info = [
        AttributeInfo(
            name="company_name",
            description="The name of the company being analyzed.",
            type="string",
        ),
        AttributeInfo(
            name="ticker",
            description="The ticker of the company being analyzed (ALWAYS USE LOWERCASE, e.g., 'aapl' not 'AAPL').",
            type="string",
        ),
        AttributeInfo(
            name="year",
            description="Year of the document REPRESENTED AS A STRING",
            type="string",
        ),
    ]

    # Define example queries for few-shot learning
    # IMPORTANT: Use lowercase tickers to match the index
    examples = [
        (
            "Is Apple's market share growth accelerating or decelerating?",
            {
                "query": "Apple 2023 market share growth drivers or inhibitors",
                "filter": 'and(eq("ticker", "aapl"), eq("year", "2023"))',
            },
        ),
        (
            "What was the key agenda of Google's business strategy in FY 2024?",
            {
                "query": "2024 Google key business strategy agenda",
                "filter": 'and(eq("ticker", "googl"), eq("year", "2024"))',
            },
        ),
        (
            "What challenges or opportunities are Nvidia executives expecting from tariffs?",
            {
                "query": "expected tariff impact challenges opportunities Nvidia",
                "filter": 'eq("ticker", "nvda")',
            },
        ),
    ]

    # Ensure workspace_url has https:// scheme
    if workspace_url and not workspace_url.startswith("http"):
        workspace_url = f"https://{workspace_url}"

    # Create VectorSearchClient with appropriate credentials
    if workspace_url and token:
        vs_client = VectorSearchClient(
            workspace_url=workspace_url,
            personal_access_token=token,
            disable_notice=True
        )
    else:
        # Fallback: try environment variables or default
        db_host = os.environ.get("DATABRICKS_HOST")
        db_token = os.environ.get("DATABRICKS_TOKEN")
        db_sp_client_id = os.environ.get("DATABRICKS_CLIENT_ID")
        db_sp_client_secret = os.environ.get("DATABRICKS_CLIENT_SECRET")

        # Ensure db_host has https:// scheme
        if db_host and not db_host.startswith("http"):
            db_host = f"https://{db_host}"

        if db_sp_client_id and db_sp_client_secret and db_host:
            vs_client = VectorSearchClient(
                workspace_url=db_host,
                service_principal_client_id=db_sp_client_id,
                service_principal_client_secret=db_sp_client_secret,
                disable_notice=True
            )
        elif db_token and db_host:
            vs_client = VectorSearchClient(
                workspace_url=db_host,
                personal_access_token=db_token,
                disable_notice=True
            )
        else:
            vs_client = VectorSearchClient(disable_notice=True)

    # Get vector search index
    vs_index = vs_client.get_index(
        endpoint_name=vs_endpoint_name,
        index_name=vs_index_name
    )

    # Create vector store
    vector_store = DatabricksVectorSearch(
        index=vs_index,
        columns=[
            vs_schema.get("primary_key"),
            vs_schema.get("doc_uri"),
            vs_schema.get("file_name"),
            vs_schema.get("ticker"),
            vs_schema.get("name"),
            vs_schema.get("form_type"),
            vs_schema.get("year"),
            vs_schema.get("page_id"),
            vs_schema.get("text"),
        ],
    )

    # Define query constructor
    doc_contents = "Detailed financial statements, balance sheets, and information that are contained in the SEC documents."
    query_constructor = load_query_constructor_runnable(
        llm=model,
        document_contents=doc_contents,
        attribute_info=metadata_field_info,
        examples=examples,
        fix_invalid=True
    )

    # Create self-query retriever with Databricks translator
    self_query_retriever = SelfQueryRetriever(
        query_constructor=query_constructor,
        vectorstore=vector_store,
        structured_query_translator=DatabricksVectorSearchTranslator(),
        search_kwargs={"k": 5, "query_type": "hybrid"},
    )

    return self_query_retriever
