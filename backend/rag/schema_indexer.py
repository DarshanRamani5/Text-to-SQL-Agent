"""
Schema Indexer — one-time setup script.

Reads every table's structure from SQLite (using PRAGMA commands),
builds rich schema chunks, embeds them, and stores them in Qdrant.

Run once:
    python -m scripts.index_schema
"""

import logging
from typing import List

from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer

from backend.config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION_NAME,
)
from backend.db.connection import get_connection

logger = logging.getLogger(__name__)


def _get_all_tables() -> List[str]:
    """Return all user table names (excludes SQLite system tables)."""
    with get_connection() as conn:
        cur = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
        )
        return [row["name"] for row in cur.fetchall()]


def _get_columns(table_name: str) -> List[dict]:
    """Return column info using SQLite PRAGMA."""
    with get_connection() as conn:
        cur = conn.execute(f'PRAGMA table_info("{table_name}");')
        return cur.fetchall()
    # Returns: cid, name, type, notnull, dflt_value, pk


def _get_foreign_keys(table_name: str) -> List[dict]:
    """Return FK constraints using SQLite PRAGMA."""
    with get_connection() as conn:
        cur = conn.execute(f'PRAGMA foreign_key_list("{table_name}");')
        return cur.fetchall()
    # Returns: id, seq, table, from, to, on_update, on_delete, match


def _get_sample_rows(table_name: str, n: int = 3) -> List[dict]:
    """Return a few sample rows for grounding context."""
    try:
        with get_connection() as conn:
            cur = conn.execute(f'SELECT * FROM "{table_name}" LIMIT {n};')
            return cur.fetchall()
    except Exception as e:
        logger.warning("Could not fetch sample rows for %s: %s", table_name, e)
        return []


def _build_schema_chunk(table_name: str) -> str:
    """
    Build a rich, human-readable schema string for a single table.
    This is what gets embedded and retrieved at query time.
    """
    columns = _get_columns(table_name)
    foreign_keys = _get_foreign_keys(table_name)
    sample_rows = _get_sample_rows(table_name)

    # Build FK map: column_name → {foreign_table, foreign_column}
    fk_map = {fk["from"]: fk for fk in foreign_keys}

    lines = [f"TABLE: {table_name}", "COLUMNS:"]
    for col in columns:
        pk_note = " (PRIMARY KEY)" if col["pk"] else ""
        null_note = "not null" if col["notnull"] else "nullable"
        fk_note = ""
        if col["name"] in fk_map:
            fk = fk_map[col["name"]]
            fk_note = f" → FK to {fk['table']}.{fk['to']}"
        lines.append(
            f"  - {col['name']} ({col['type']}, {null_note}{pk_note}){fk_note}"
        )

    if foreign_keys:
        lines.append("RELATIONSHIPS:")
        for fk in foreign_keys:
            lines.append(
                f"  - {table_name}.{fk['from']} references {fk['table']}.{fk['to']}"
            )

    if sample_rows:
        lines.append("SAMPLE ROWS (first 3):")
        for row in sample_rows:
            truncated = {
                k: (str(v)[:50] if v is not None else "NULL")
                for k, v in row.items()
            }
            lines.append(f"  {truncated}")

    return "\n".join(lines)


def build_schema_index(force: bool = False) -> None:
    """
    Index all SQLite tables into Qdrant Cloud.

    Args:
        force: If True, deletes and rebuilds the collection from scratch.
    """
    if not QDRANT_URL:
        raise ValueError("QDRANT_URL is missing in .env! Please create a Qdrant Cloud account, get your cluster URL and API key, and add them to the .env file.")

    client = QdrantClient(
        url=QDRANT_URL,
        api_key=QDRANT_API_KEY,
    )

    logger.info("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer("all-MiniLM-L6-v2")
    vector_size = model.get_sentence_embedding_dimension()

    if force:
        try:
            client.delete_collection(QDRANT_COLLECTION_NAME)
            logger.info("Deleted existing collection '%s'", QDRANT_COLLECTION_NAME)
        except Exception:
            pass

    # Ensure collection exists
    try:
        client.get_collection(QDRANT_COLLECTION_NAME)
    except Exception:
        client.create_collection(
            collection_name=QDRANT_COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=vector_size, distance=models.Distance.COSINE
            ),
        )
        logger.info("Created new collection '%s'", QDRANT_COLLECTION_NAME)

    tables = _get_all_tables()
    logger.info("Found %d tables to index: %s", len(tables), tables)

    if not tables:
        logger.warning("No tables found to index!")
        return

    documents, metadatas = [], []
    for table in tables:
        chunk = _build_schema_chunk(table)
        documents.append(chunk)
        metadatas.append({"table_name": table, "document": chunk})
        logger.debug("Built schema chunk for '%s'", table)

    # Compute embeddings
    logger.info("Computing embeddings for %d tables...", len(documents))
    embeddings = model.encode(documents).tolist()

    # Upload to Qdrant
    points = [
        models.PointStruct(
            id=idx,
            vector=embedding,
            payload=metadata
        )
        for idx, (embedding, metadata) in enumerate(zip(embeddings, metadatas))
    ]

    client.upsert(
        collection_name=QDRANT_COLLECTION_NAME,
        points=points,
    )
    logger.info("✅ Indexed %d schema chunks into Qdrant Cloud.", len(documents))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    build_schema_index(force=True)
    print("Schema index built successfully.")
