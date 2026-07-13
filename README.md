# 🤖 Self-Healing Text-to-SQL Agent

A production-grade AI agent that converts plain English questions into SQL, executes them against uploaded SQLite databases, and **automatically fixes errors through a self-healing retry loop** — showing every reasoning step in a Streamlit UI.

Built with **LangGraph**, **LangChain**, **Qdrant**, **FastAPI**, and **SQLite**.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────┐
│   Schema Retriever  │  ← Qdrant vector search (finds relevant tables)
└────────┬────────────┘
         │
    ┌────▼────────────┐
    │  SQL Generator  │◄──────────────────────────┐
    └────┬────────────┘                            │
         │                                         │ error + context
    ┌────▼────────────┐                            │ (self-healing loop)
    │  SQL Executor   │                            │
    └────┬────────────┘                            │
         │                                         │
    ┌────▼──────┐  error, retries < 3   ───────────┘
    │  Router   │
    └──┬────┬───┘
       │    │
    success  retries ≥ 3
       │         │
  ┌────▼───┐  ┌──▼──────────────┐
  │Formatter│  │Max Retry Handler│
  └────┬────┘  └─────────────────┘
       │
    Final Answer
```

**The key insight:** After a SQL execution error, the agent doesn't start over — it reads the exact PostgreSQL error message, adds it to the LangGraph state, and feeds it back to the SQL Generator. The LLM now knows *what went wrong* and can fix it specifically. This is the **ReAct (Reason → Act → Observe)** loop applied to a real SDE problem.

---

## Project Structure

```
sql-agent/
├── main.py                    # FastAPI app (REST API)
├── requirements.txt
├── docker-compose.yml         # Spins up PostgreSQL
├── .env.example               # Copy to .env and fill in
│
├── backend/
│   ├── config.py              # All config loaded from .env
│   ├── agent/
│   │   ├── state.py           # AgentState TypedDict (LangGraph state)
│   │   ├── prompts.py         # All LLM prompt templates
│   │   ├── nodes.py           # LangGraph node functions (core logic)
│   │   └── graph.py           # Graph assembly + run_agent() entry point
│   ├── db/
│   │   ├── connection.py      # SQLite connection manager
│   │   └── executor.py        # SQL execution with safety guards
│   └── rag/
│       ├── schema_indexer.py  # Dynamically reads SQLite schema → Qdrant
│       └── retriever.py       # Per-query: fetches relevant schema chunks
│
├── frontend/
│   └── app.py                 # Streamlit UI with step trace viewer
│
├── scripts/
│   ├── setup_chinook.py       # Downloads + loads Chinook sample DB
│   ├── index_schema.py        # Indexes DB schema into ChromaDB
│   └── test_agent.py          # End-to-end smoke tests
│
└── data/                      # Downloaded SQL files go here
```

---

## Quick Start

**Prerequisites:** Python 3.10+ and API keys for Google Gemini / Groq / OpenRouter, plus a free Qdrant Cloud URL/Key. Nothing else — no Docker, no database server needed.

### 1. Clone and install
```bash
git clone https://github.com/yourusername/sql-agent.git
cd sql-agent
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment
```bash
cp .env.example .env
# Open .env and set your GOOGLE_API_KEY and QDRANT_URL/QDRANT_API_KEY
```

### 3. Start the FastAPI backend
```bash
uvicorn main:app --reload --port 8000
```

### 4. Start the Streamlit frontend (new terminal)
```bash
streamlit run frontend/app.py
```
Open **http://localhost:8501** in your browser.

### 5. Upload your Database
Once the UI is running, you can simply **upload any `.sqlite` database file directly through the Streamlit sidebar**. The backend will automatically parse the tables, extract schemas and sample rows, and index them into Qdrant Cloud on the fly! Start asking questions!

---

## Example Queries to Try

| Query | Why it's interesting |
|---|---|
| `Who are the top 5 customers by total invoice amount?` | 3-table join: Customer + Invoice + InvoiceLine |
| `Which genre has the most tracks?` | GROUP BY + ORDER BY + LIMIT |
| `What is the average track length per genre?` | Aggregate with unit conversion |
| `Which employee has handled the most customers?` | Self-referential Employee table |
| `Show total revenue by country` | Geo aggregation |
| `List all albums by AC/DC` | Specific artist lookup |

---

## How the Self-Healing Works (Interview Explanation)

```
Attempt 1: "Show top customers"
  LLM writes: SELECT name FROM Customers ORDER BY total DESC LIMIT 5
  Error: column "total" does not exist

State now contains: { previous_sql, error_message, retry_count: 1 }

Attempt 2: LLM receives the error + original schema context
  LLM writes: SELECT c.FirstName, SUM(i.Total) AS revenue
              FROM Customer c JOIN Invoice i ON c.CustomerId = i.CustomerId
              GROUP BY c.CustomerId ORDER BY revenue DESC LIMIT 5
  Result: 5 rows ✅
```

The LangGraph state object accumulates error context across attempts — this is **stateful error recovery**, not just retrying the same prompt.

---

## API Reference

```
POST /query         → Run the agent
POST /upload        → Upload a new SQLite DB & Trigger Qdrant Indexing
GET  /health        → DB + Qdrant health check
GET  /tables        → List indexed tables
GET  /docs          → Swagger UI (auto-generated by FastAPI)
```

**POST /query example:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Who are the top 5 customers by revenue?"}'
```

---



---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent orchestration | LangGraph 0.2 |
| LLM calls | LangChain + Gemini/Groq/OpenRouter Fallback Chain |
| Vector DB | Qdrant Cloud |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` (Local) |
| Database | SQLite (Dynamic Uploads) |
| Backend API | FastAPI + Uvicorn |
| Frontend | Streamlit |
| Sample data | Chinook Database |
