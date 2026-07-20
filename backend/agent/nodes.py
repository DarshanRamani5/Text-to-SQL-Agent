"""
LangGraph node functions.

Each function receives the current AgentState, performs exactly one job,
appends a StepTrace to state["steps"], and returns the updated state.

Node flow:
    schema_retriever_node
        → sql_generator_node
            → sql_executor_node
                ─ success → result_handler_node → END
                ─ error, retry_count < MAX_RETRIES → sql_generator_node (loop)
                ─ error, retry_count >= MAX_RETRIES → max_retry_handler_node → END
"""

import re
import logging
import os
import uuid
import pandas as pd
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from backend.config import (
    LLM_TEMPERATURE,
    MAX_RETRIES,
    SCHEMA_CHUNKS_TO_RETRIEVE,
    DOWNLOAD_DIR,
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    OPENROUTER_MODEL,
    GROQ_API_KEY,
    GROQ_BASE_URL,
    GROQ_MODEL,
)
from backend.agent.state import AgentState
from backend.agent.prompts import (
    SQL_GENERATOR_SYSTEM_PROMPT,
    SQL_GENERATOR_FIRST_ATTEMPT_PROMPT,
    SQL_GENERATOR_RETRY_PROMPT,
)
from backend.rag.retriever import get_schema_context
from backend.db.executor import execute_sql

logger = logging.getLogger(__name__)

# Module-level cache — skip rate-limited providers for 60s
_provider_skip_until = {
    "gemini": 0.0,
    "groq": 0.0,
    "openrouter": 0.0,
}


def _make_gemini_llm():
    """Construct ChatGoogleGenerativeAI instance."""
    import os
    from langchain_google_genai import ChatGoogleGenerativeAI
    
    api_key = os.getenv("GOOGLE_API_KEY", GOOGLE_API_KEY)
    model = os.getenv("GEMINI_MODEL", GEMINI_MODEL)
    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")
    return ChatGoogleGenerativeAI(
        model=model, google_api_key=api_key, 
        temperature=float(os.getenv("LLM_TEMPERATURE", str(LLM_TEMPERATURE))), max_retries=0
    )


def _make_openai_compatible_llm(api_key: str, base_url: str, model: str):
    """Construct a generic ChatOpenAI instance for Groq, OpenRouter, Together, etc."""
    from langchain_openai import ChatOpenAI
    if not api_key:
        raise ValueError(f"API key missing for {base_url}")
    return ChatOpenAI(
        model=model, temperature=float(os.getenv("LLM_TEMPERATURE", str(LLM_TEMPERATURE))),
        openai_api_key=api_key, openai_api_base=base_url, max_retries=0
    )


def _invoke_with_fallback(messages: list, caller: str = "agent"):
    """
    Try LLM providers in order: Gemini -> Groq -> OpenRouter.
    If a provider is rate limited, skip it for 60 seconds.
    """
    global _provider_skip_until
    import time
    import os

    providers = [
        ("gemini", _make_gemini_llm),
        ("groq", lambda: _make_openai_compatible_llm(os.getenv("GROQ_API_KEY", GROQ_API_KEY), os.getenv("GROQ_BASE_URL", GROQ_BASE_URL), os.getenv("GROQ_MODEL", GROQ_MODEL))),
        ("openrouter", lambda: _make_openai_compatible_llm(os.getenv("OPENROUTER_API_KEY", OPENROUTER_API_KEY), os.getenv("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL), os.getenv("OPENROUTER_MODEL", OPENROUTER_MODEL))),
    ]

    for provider_name, make_llm_func in providers:
        # Skip if recently rate-limited
        if time.time() < _provider_skip_until[provider_name]:
            logger.info("[%s] Skipping %s (rate-limited, will retry in %.0fs)", caller, provider_name, _provider_skip_until[provider_name] - time.time())
            continue
            
        try:
            llm = make_llm_func()
            response = llm.invoke(messages)
            
            # Extract text content — Gemini may return structured parts
            # e.g. [{'type': 'text', 'text': '...', 'extras': {...}}]
            content = response.content
            if isinstance(content, list):
                # Extract text from structured content parts
                text_parts = []
                for part in content:
                    if isinstance(part, dict) and "text" in part:
                        text_parts.append(part["text"])
                    elif isinstance(part, str):
                        text_parts.append(part)
                content = "\n".join(text_parts) if text_parts else str(content)
            
            # Extract actual model name safely
            actual_model = getattr(llm, "model", getattr(llm, "model_name", "unknown"))
            logger.info("[%s] %s succeeded (%s)", caller, provider_name, actual_model)
            return content, f"{provider_name} ({actual_model})"
            
        except ValueError as e:
            # Missing API key - silently skip to next provider
            logger.debug("[%s] Skipping %s: %s", caller, provider_name, e)
            continue
        except Exception as e:
            err_str = str(e)
            logger.warning("[%s] %s failed: %s", caller, provider_name, e)
            
            # If rate-limited or quota exhausted, back off for 60 seconds
            if any(term in err_str for term in ["429", "RESOURCE_EXHAUSTED", "rate_limit_exceeded", "503", "UNAVAILABLE"]):
                _provider_skip_until[provider_name] = time.time() + 60
                logger.warning("[%s] %s rate-limited — skipping for 60s", caller, provider_name)
            continue

    raise RuntimeError(
        "All configured LLM providers (Gemini, Groq, OpenRouter) were exhausted or misconfigured. "
        "Please check your API keys in the .env file."
    )


def _parse_llm_response(raw: str) -> tuple[str, str]:
    """Parse the XML tags <sql> and <explanation> from the LLM output."""
    raw = str(raw) if not isinstance(raw, str) else raw
    # Strip Qwen3 <think>...</think> reasoning blocks
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    
    sql_match = re.search(r"<sql>(.*?)</sql>", cleaned, flags=re.DOTALL | re.IGNORECASE)
    expl_match = re.search(r"<explanation>(.*?)</explanation>", cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    sql = sql_match.group(1).strip() if sql_match else ""
    expl = expl_match.group(1).strip() if expl_match else ""
    
    # Fallback if the LLM forgot tags
    if not sql:
        sql = re.sub(r"```(?:sql)?", "", cleaned, flags=re.IGNORECASE)
        sql = sql.replace("```", "").strip()
        
    return sql, expl


# ── Node 1: Schema RAG ─────────────────────────────────────────────────────────
def schema_retriever_node(state: AgentState) -> AgentState:
    """
    Query Qdrant to retrieve the most relevant table schemas
    based on the user's natural language question.
    """
    logger.info("[Node] schema_retriever")
    query = state["user_query"]

    schema_context = get_schema_context(
        query=query,
        n_results=SCHEMA_CHUNKS_TO_RETRIEVE,
    )

    state["schema_context"] = schema_context
    
    # Extract table names from the retrieved schema chunks for a clean summary
    retrieved_tables = re.findall(r"TABLE:\s*(\S+)", schema_context)
    table_list = ", ".join(retrieved_tables) if retrieved_tables else "unknown"
    
    state["steps"].append({
        "node": "Schema Retriever",
        "thought": f"I need to find tables relevant to: '{query}'",
        "action": f"Queried Qdrant vector store (top {SCHEMA_CHUNKS_TO_RETRIEVE} chunks)",
        "observation": f"Retrieved {len(retrieved_tables)} table schema(s): {table_list}",
    })
    return state


# ── Node 2: SQL Generator ──────────────────────────────────────────────────────
def sql_generator_node(state: AgentState) -> AgentState:
    """
    Generate (or regenerate with error context) a SQL query using the LLM.
    On the first call retry_count == 0, so we use the simple prompt.
    On retries we include the previous SQL and the error message.
    """
    logger.info("[Node] sql_generator (attempt %d)", state["retry_count"] + 1)

    retry_count = state["retry_count"]
    is_retry = retry_count > 0

    if is_retry:
        human_prompt = SQL_GENERATOR_RETRY_PROMPT.format(
            schema_context=state["schema_context"],
            user_query=state["user_query"],
            retry_count=retry_count,
            previous_sql=state.get("generated_sql", ""),
            execution_error=state.get("execution_error", "Unknown error"),
        )
        thought = (
            f"My previous SQL failed with: '{state.get('execution_error', '')}'. "
            "Let me analyse the schema again and write a corrected query."
        )
    else:
        human_prompt = SQL_GENERATOR_FIRST_ATTEMPT_PROMPT.format(
            schema_context=state["schema_context"],
            user_query=state["user_query"],
        )
        thought = "I have the schema context. Let me generate SQL for the user's question."

    messages = [
        SystemMessage(content=SQL_GENERATOR_SYSTEM_PROMPT),
        HumanMessage(content=human_prompt),
    ]

    response_text, model_name = _invoke_with_fallback(messages, caller="sql_generator")
    sql, expl = _parse_llm_response(response_text)

    state["generated_sql"] = sql
    if expl:
        state["sql_explanation"] = expl
        
    state["execution_error"] = None  # reset error before next execution attempt
    state["steps"].append({
        "node": f"SQL Generator {'(retry #' + str(retry_count) + ')' if is_retry else ''}",
        "thought": thought,
        "action": f"Called {model_name} to generate SQL and Explanation",
        "observation": f"Generated SQL:\n{sql}",
    })
    return state


# ── Node 3: SQL Executor ───────────────────────────────────────────────────────
def sql_executor_node(state: AgentState) -> AgentState:
    """
    Execute the generated SQL against SQLite.
    On success: store rows in execution_result.
    On failure: store error string in execution_error and increment retry_count.
    """
    logger.info("[Node] sql_executor")
    sql = state["generated_sql"]

    try:
        rows, column_names = execute_sql(sql)
        state["execution_result"] = rows
        state["column_names"] = column_names
        state["execution_error"] = None
        state["steps"].append({
            "node": "SQL Executor",
            "thought": "Let me run this SQL against the database.",
            "action": "Executed SQL against SQLite",
            "observation": f"Success — returned {len(rows)} row(s). "
                          f"Columns: {column_names}",
        })
    except Exception as e:
        error_msg = str(e)
        state["execution_result"] = None
        state["execution_error"] = error_msg
        state["retry_count"] = state.get("retry_count", 0) + 1
        state["steps"].append({
            "node": "SQL Executor",
            "thought": "Let me run this SQL against the database.",
            "action": "Failed to execute SQL",
            "observation": f"Error (attempt {state['retry_count']}): {error_msg}",
        })
        logger.warning("[Node] sql_executor error: %s", error_msg)

    return state


# ── Node 4: Result Handler ─────────────────────────────────────────────────────

# Maximum rows to return in a single response to avoid payload bloat
MAX_RESULT_ROWS = 500

def result_handler_node(state: AgentState) -> AgentState:
    """
    Lightweight result handler — passes raw query results directly
    to the frontend and uses an LLM to generate a natural language
    explanation of the SQL query.

    Caps results at MAX_RESULT_ROWS to prevent oversized responses.
    """
    logger.info("[Node] result_handler")

    rows = state.get("execution_result") or []
    total_rows = len(rows)

    # 1. Format result summary
    if total_rows > MAX_RESULT_ROWS:
        os.makedirs(DOWNLOAD_DIR, exist_ok=True)
        filename = f"result_{uuid.uuid4().hex[:8]}.csv"
        filepath = os.path.join(DOWNLOAD_DIR, filename)
        
        # Write full dataset to CSV
        pd.DataFrame(rows).to_csv(filepath, index=False)
        state["csv_download_path"] = filename
        
        # Slice for API response
        state["execution_result"] = rows[:MAX_RESULT_ROWS]
        
        state["final_answer"] = (
            f"Query executed successfully. Showing {MAX_RESULT_ROWS} of {total_rows} total rows in the UI. "
            "Download the CSV for the complete dataset."
        )
    else:
        state["csv_download_path"] = None
        state["final_answer"] = f"Query executed successfully. Returned {total_rows} row(s)."

    state["is_success"] = True
    state["steps"].append({
        "node": "Result Handler",
        "thought": "SQL executed successfully. Passing results directly to the frontend.",
        "action": f"Collected {total_rows} row(s) from the database",
        "observation": state.get("sql_explanation", "No explanation generated."),
    })
    return state


# ── Node 5: Max Retry Handler ──────────────────────────────────────────────────
def max_retry_handler_node(state: AgentState) -> AgentState:
    """
    Called when the agent has hit MAX_RETRIES and still cannot produce
    a working SQL query. Returns a graceful error to the user.
    """
    logger.error("[Node] max_retry_handler — giving up after %d attempts", MAX_RETRIES)
    last_error = state.get("execution_error", "Unknown error")

    state["final_answer"] = (
        f"I was unable to generate a working SQL query after {MAX_RETRIES} attempts. "
        f"The last error was: {last_error}\n\n"
        "Suggestions:\n"
        "• Rephrase your question with more specific table or column names.\n"
        "• Check that the database schema has been indexed correctly.\n"
        "• Try a simpler version of the query first."
    )
    state["is_success"] = False
    state["steps"].append({
        "node": "Max Retry Handler",
        "thought": f"I've tried {MAX_RETRIES} times and keep getting errors.",
        "action": "Abort and return graceful error to user",
        "observation": state["final_answer"],
    })
    return state


# ── Conditional edge function ──────────────────────────────────────────────────
def should_retry_or_succeed(state: AgentState) -> str:
    """
    Router called after sql_executor_node.
    Returns one of: "success", "retry", "max_retries"
    """
    if state.get("execution_error") is None:
        return "success"
    if state.get("retry_count", 0) >= MAX_RETRIES:
        return "max_retries"
    return "retry"
