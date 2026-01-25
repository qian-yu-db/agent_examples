from databricks.vector_search.client import VectorSearchClient
from langchain_community.vectorstores import DatabricksVectorSearch
from langchain_core.language_models import BaseLanguageModel
from langchain_classic.chains.query_constructor.schema import AttributeInfo
from langchain_classic.chains.query_constructor.base import load_query_constructor_runnable
from langchain_classic.retrievers.self_query.base import SelfQueryRetriever
from langchain_community.query_constructors.databricks_vector_search import DatabricksVectorSearchTranslator


def load_self_querying_retriever(
    model: BaseLanguageModel, vs_index_name: str, vs_schema: dict, vs_endpoint_name: str
) -> SelfQueryRetriever:
    """
    Load a self-querying retriever for SEC 10K documents.

    Args:
        model: LLM model to use for query construction
        endpoint_name: Vector search endpoint name
        index_name: Vector search index name
        vs_schema: Vector search schema configuration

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

    # Create vector store
    vs_client = VectorSearchClient()
    vs_index = vs_client.get_index(
        endpoint_name=vs_endpoint_name,
        index_name=vs_index_name
    )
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

    # Create self-query retriever with fixed translator
    self_query_retriever = SelfQueryRetriever(
        query_constructor=query_constructor,
        vectorstore=vector_store,
        structured_query_translator=DatabricksVectorSearchTranslator(),
        search_kwargs={"k": 5, "query_type": "hybrid"},
    )

    return self_query_retriever
