"""
LangGraph node functions.

Each function receives the current AgentState, performs exactly one job,
appends a StepTrace to state["steps"], and returns the updated state.

Node flow:
    schema_retriever_node
        → sql_generator_node
            → sql_executor_node
                ─ success → response_formatter_node → END
                ─ error, retry_count < MAX_RETRIES → sql_generator_node (loop)
                ─ error, retry_count >= MAX_RETRIES → max_retry_handler_node → END
"""

import re
import json
import logging
from typing import Any

from langchain_core.messages import SystemMessage, HumanMessage

from backend.config import (
    LLM_MODEL,
    LLM_TEMPERATURE,
    MAX_RETRIES,
    SCHEMA_CHUNKS_TO_RETRIEVE,
    GOOGLE_API_KEY,
    GEMINI_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
)
from backend.agent.state import AgentState
from backend.agent.prompts import (
    SQL_GENERATOR_SYSTEM_PROMPT,
    SQL_GENERATOR_FIRST_ATTEMPT_PROMPT,
    SQL_GENERATOR_RETRY_PROMPT,
    RESPONSE_FORMATTER_SYSTEM_PROMPT,
    RESPONSE_FORMATTER_PROMPT,
)
from backend.rag.retriever import get_schema_context
from backend.db.executor import execute_sql

logger = logging.getLogger(__name__)

# ── Free model fallback chain (OpenRouter — only used if Gemini fails) ─────────
FREE_MODEL_CHAIN = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-3-27b-it:free",
    "google/gemma-4-31b-it:free",
    "nousresearch/hermes-3-llama-3.1-405b:free",
    "meta-llama/llama-3.2-3b-instruct:free",
]

# Module-level cache — stores the index of the last working fallback model
_working_model_idx: int = 0

# Module-level cache — skip Gemini until this timestamp (avoids hammering rate-limited API)
_gemini_skip_until: float = 0.0

# Module-level cache — reuse Gemini LLM instance across calls
_cached_gemini_llm = None


def _make_gemini_llm():
    """Construct (or reuse cached) ChatGoogleGenerativeAI instance."""
    global _cached_gemini_llm
    if _cached_gemini_llm is not None:
        return _cached_gemini_llm

    import os
    from dotenv import load_dotenv
    load_dotenv(override=True)

    from langchain_google_genai import ChatGoogleGenerativeAI

    api_key = os.getenv("GOOGLE_API_KEY", GOOGLE_API_KEY)
    model = os.getenv("GEMINI_MODEL", GEMINI_MODEL)

    if not api_key:
        raise ValueError("GOOGLE_API_KEY not set")

    _cached_gemini_llm = ChatGoogleGenerativeAI(
        model=model,
        google_api_key=api_key,
        temperature=float(os.getenv("LLM_TEMPERATURE", str(LLM_TEMPERATURE))),
        max_retries=2,  # 2 attempts — handles transient 503s, but fails fast for persistent errors
    )
    return _cached_gemini_llm


def _make_openrouter_llm(model: str):
    """Construct a ChatOpenAI pointed at OpenRouter with the given model (free fallback)."""
    import os
    from dotenv import load_dotenv
    load_dotenv(override=True)

    api_key = os.getenv("OPENROUTER_API_KEY", OPENROUTER_API_KEY)
    if not api_key:
        raise ValueError("OPENROUTER_API_KEY not set — skipping OpenRouter fallback")

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=model,
        temperature=float(os.getenv("LLM_TEMPERATURE", str(LLM_TEMPERATURE))),
        openai_api_key=api_key,
        openai_api_base=os.getenv("OPENROUTER_BASE_URL", OPENROUTER_BASE_URL),
    )


def _invoke_with_fallback(messages: list, caller: str = "agent"):
    """
    Try Gemini first. If it fails, fall back through the OpenRouter free model chain.
    Returns the LLM response content string and the model name used.
    """
    global _working_model_idx, _gemini_skip_until

    import time

    # ── Attempt 1: Gemini (skip if recently rate-limited) ─────────────────
    if time.time() >= _gemini_skip_until:
        try:
            llm = _make_gemini_llm()
            response = llm.invoke(messages)
            model_name = f"gemini ({llm.model})"
            logger.info("[%s] Gemini succeeded (%s)", caller, llm.model)
            return response.content, model_name
        except Exception as e:
            err_str = str(e)
            logger.warning("[%s] Gemini failed: %s — falling back to OpenRouter free models", caller, e)
            # If rate-limited (429), skip Gemini for 60 seconds to avoid wasting quota
            if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                _gemini_skip_until = time.time() + 60
                logger.warning("[%s] Gemini rate-limited — skipping for 60s", caller)
    else:
        logger.info("[%s] Skipping Gemini (rate-limited, will retry in %.0fs)", caller, _gemini_skip_until - time.time())

    # ── Attempt 2+: OpenRouter free chain ──────────────────────────────────
    for idx in range(_working_model_idx, len(FREE_MODEL_CHAIN)):
        model = FREE_MODEL_CHAIN[idx]
        try:
            llm = _make_openrouter_llm(model)
            response = llm.invoke(messages)
            _working_model_idx = idx  # cache the working model
            logger.info("[%s] OpenRouter model %s succeeded", caller, model)
            return response.content, model
        except Exception as e:
            logger.warning("[%s] OpenRouter model %s failed: %s", caller, model, e)
            continue

    # ── Wrap around from the beginning if we started mid-chain ─────────────
    for idx in range(0, _working_model_idx):
        model = FREE_MODEL_CHAIN[idx]
        try:
            llm = _make_openrouter_llm(model)
            response = llm.invoke(messages)
            _working_model_idx = idx
            logger.info("[%s] OpenRouter model %s succeeded (wrap-around)", caller, model)
            return response.content, model
        except Exception as e:
            logger.warning("[%s] OpenRouter model %s failed: %s", caller, model, e)
            continue

    raise RuntimeError(
        "All LLM providers exhausted (Gemini + all OpenRouter free models). "
        "Check your GOOGLE_API_KEY or OPENROUTER_API_KEY in .env."
    )


def _extract_sql(raw: str) -> str:
    """Strip markdown fences, Qwen3 thinking traces, and whitespace from LLM output."""
    # Strip Qwen3 <think>...</think> reasoning blocks
    cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE)
    # Remove ```sql ... ``` or ``` ... ```
    cleaned = re.sub(r"```(?:sql)?", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.replace("```", "").strip()
    return cleaned


# ── Node 1: Schema RAG ─────────────────────────────────────────────────────────
def schema_retriever_node(state: AgentState) -> AgentState:
    """
    Query ChromaDB to retrieve the most relevant table schemas
    for the user's question.
    """
    logger.info("[Node] schema_retriever")
    query = state["user_query"]

    schema_context = get_schema_context(
        query=query,
        n_results=SCHEMA_CHUNKS_TO_RETRIEVE,
    )

    state["schema_context"] = schema_context
    state["steps"].append({
        "node": "Schema Retriever",
        "thought": f"I need to find tables relevant to: '{query}'",
        "action": f"Queried ChromaDB vector store (top {SCHEMA_CHUNKS_TO_RETRIEVE} chunks)",
        "observation": f"Retrieved schema context ({len(schema_context)} chars):\n{schema_context[:400]}...",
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
    sql = _extract_sql(response_text)

    state["generated_sql"] = sql
    state["execution_error"] = None  # reset error before next execution attempt
    state["steps"].append({
        "node": f"SQL Generator {'(retry #' + str(retry_count) + ')' if is_retry else ''}",
        "thought": thought,
        "action": f"Called {model_name} to generate SQL",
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
            "action": f"Executed: {sql}",
            "observation": f"✅ Success — returned {len(rows)} row(s). "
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
            "action": f"Executed: {sql}",
            "observation": f"❌ Error (attempt {state['retry_count']}): {error_msg}",
        })
        logger.warning("[Node] sql_executor error: %s", error_msg)

    return state


# ── Node 4: Response Formatter ─────────────────────────────────────────────────
def response_formatter_node(state: AgentState) -> AgentState:
    """
    Converts the raw SQL result rows into a natural language answer.
    """
    logger.info("[Node] response_formatter")

    rows = state.get("execution_result") or []
    row_count = len(rows)

    # Build a compact preview of results for the LLM (cap at 10 rows)
    preview_rows = rows[:10]
    result_preview = json.dumps(preview_rows, indent=2, default=str)

    prompt = RESPONSE_FORMATTER_PROMPT.format(
        user_query=state["user_query"],
        generated_sql=state["generated_sql"],
        row_count=row_count,
        result_preview=result_preview,
    )

    messages = [
        SystemMessage(content=RESPONSE_FORMATTER_SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    response_text, model_name = _invoke_with_fallback(messages, caller="response_formatter")
    answer = response_text.strip()

    state["final_answer"] = answer
    state["is_success"] = True
    state["steps"].append({
        "node": "Response Formatter",
        "thought": "I have the query results. Let me explain them in plain English.",
        "action": f"Formatted {row_count} rows into a natural language response (via {model_name})",
        "observation": answer,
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
