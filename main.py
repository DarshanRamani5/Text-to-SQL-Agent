"""
FastAPI application — REST API wrapper around the LangGraph agent.

Endpoints:
    POST /query          — Run the agent on a natural language question
    GET  /health         — DB + Qdrant health check
    GET  /tables         — List all indexed tables
"""

import logging
from typing import Any

import os
import shutil
from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel, Field

from backend.agent.graph import run_agent
from backend.db.connection import test_connection
from backend.rag.retriever import list_indexed_tables
from backend.rag.schema_indexer import build_schema_index
from backend.config import UPLOAD_DIR, SQLITE_DB_PATH

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Self-Healing Text-to-SQL Agent",
    description=(
        "Ask natural language questions about your database. "
        "The agent auto-generates SQL, executes it, and self-heals on errors."
    ),
    version="1.0.0",
)

# Allow Streamlit frontend (local + Render production)
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Render assigns dynamic subdomains; wildcard is safe for public read-only API
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(UPLOAD_DIR, exist_ok=True)


# ── Request / Response Models ──────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=3,
        example="Who are the top 5 customers by total purchase amount?",
    )


class StepTrace(BaseModel):
    node: str
    thought: str
    action: str
    observation: str


class QueryResponse(BaseModel):
    question: str
    final_answer: str
    generated_sql: str
    column_names: list[str]
    rows: list[dict[str, Any]]
    retry_count: int
    is_success: bool
    steps: list[StepTrace]


class HealthResponse(BaseModel):
    status: str
    database: bool
    chroma_tables_indexed: int


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """
    Root endpoint — returns 200 OK so Render's health checker is satisfied.
    Render pings GET / and HEAD / to confirm the service is alive.
    """
    return {
        "service": "SQLMind API",
        "status": "online",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    """
    Run the self-healing Text-to-SQL agent on a natural language question.

    The agent will:
    1. Retrieve relevant schema context from Qdrant
    2. Generate SQL using the LLM
    3. Execute SQL against PostgreSQL
    4. Self-heal (retry with error context) up to MAX_RETRIES times
    5. Format a natural language response
    """
    logger.info("Received query: '%s'", req.question)

    try:
        state = run_agent(req.question)
    except RuntimeError as e:
        # e.g. Qdrant not indexed yet
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.exception("Unexpected agent error")
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")

    return QueryResponse(
        question=req.question,
        final_answer=state["final_answer"],
        generated_sql=state.get("generated_sql", ""),
        column_names=state.get("column_names", []),
        rows=state.get("execution_result") or [],
        retry_count=state.get("retry_count", 0),
        is_success=state.get("is_success", False),
        steps=[StepTrace(**s) for s in state.get("steps", [])],
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check database connectivity and Qdrant index status."""
    db_ok = test_connection()
    try:
        tables = list_indexed_tables()
        chroma_count = len(tables)
    except Exception:
        chroma_count = 0

    status = "ok" if db_ok else "degraded"
    return HealthResponse(
        status=status,
        database=db_ok,
        chroma_tables_indexed=chroma_count,
    )


@app.post("/upload")
async def upload_database(file: UploadFile = File(...)):
    """Upload a SQLite database, save it, and index it into Qdrant."""
    if not file.filename.endswith(".sqlite") and not file.filename.endswith(".db"):
        raise HTTPException(status_code=400, detail="Only .sqlite or .db files are allowed")

    # Read file to check size
    contents = await file.read()
    if len(contents) > 50 * 1024 * 1024:  # 50 MB
        raise HTTPException(status_code=400, detail="File too large. Max 50MB allowed.")

    try:
        # Save to active path
        with open(SQLITE_DB_PATH, "wb") as f:
            f.write(contents)

        # Re-build schema index
        build_schema_index(force=True)

        return {"status": "success", "message": "Database uploaded and indexed successfully!"}
    except Exception as e:
        logger.exception("Upload failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/tables")
async def get_tables():
    """List all tables currently indexed in Qdrant."""
    try:
        tables = list_indexed_tables()
        return {"tables": tables, "count": len(tables)}
    except Exception as e:
        raise HTTPException(status_code=503, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
