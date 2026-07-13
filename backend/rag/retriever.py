"""
Schema Retriever — queries Qdrant to get relevant table schemas.

Called by schema_retriever_node before every SQL generation attempt.
"""

import logging
from functools import lru_cache

from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from backend.config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION_NAME,
    SCHEMA_CHUNKS_TO_RETRIEVE,
)

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_qdrant_client():
    if not QDRANT_URL:
        raise RuntimeError("QDRANT_URL is missing in .env! Cannot connect to vector store.")
    return QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


@lru_cache(maxsize=1)
def _get_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def get_schema_context(query: str, n_results: int = SCHEMA_CHUNKS_TO_RETRIEVE) -> str:
    """
    Retrieve the most relevant table schema chunks for a natural language query.
    """
    client = _get_qdrant_client()
    model = _get_embedding_model()

    try:
        # Check if collection exists
        client.get_collection(QDRANT_COLLECTION_NAME)
    except Exception:
        raise RuntimeError(
            "Qdrant schema store is empty. "
            "Please upload a database first."
        )

    # Count points
    count_result = client.count(collection_name=QDRANT_COLLECTION_NAME)
    total = count_result.count
    if total == 0:
        raise RuntimeError(
            "Qdrant schema store is empty. "
            "Please upload a database first."
        )

    n_results = min(n_results, total)

    query_vector = model.encode(query).tolist()

    search_result = client.query_points(
        collection_name=QDRANT_COLLECTION_NAME,
        query=query_vector,
        limit=n_results,
    ).points

    docs = [hit.payload.get("document", "") for hit in search_result if hit.payload]
    dists = [hit.score for hit in search_result]

    logger.debug(
        "Retrieved %d schema chunks for query '%s'. Scores: %s",
        len(docs), query, [f"{d:.3f}" for d in dists],
    )

    formatted = "\n\n---\n\n".join(docs)
    return formatted


def list_indexed_tables() -> list[str]:
    """Return the names of all tables currently in the schema store."""
    client = _get_qdrant_client()
    try:
        # Fetch all points (assuming reasonably small schema < 100 tables)
        res = client.scroll(
            collection_name=QDRANT_COLLECTION_NAME,
            limit=100,
            with_payload=True,
            with_vectors=False
        )
        points, _ = res
        return [p.payload["table_name"] for p in points if p.payload]
    except Exception:
        return []
