"""Test: Does LangGraph v1.2.4 properly handle state in retry loops with plain TypedDict?"""

from typing import TypedDict, List, Optional
from langgraph.graph import StateGraph, END


class TestState(TypedDict):
    count: int
    retry_count: int
    error: Optional[str]
    steps: List[str]


def generator(state):
    """Simulates sql_generator_node — makes an 'LLM call'."""
    state["steps"].append(f"generator (attempt {state['retry_count'] + 1})")
    state["error"] = None
    return state


def executor(state):
    """Simulates sql_executor_node — always fails to test retry behavior."""
    state["steps"].append(f"executor (attempt {state['retry_count'] + 1})")
    # Simulate failure every time
    state["error"] = "simulated error"
    state["retry_count"] = state.get("retry_count", 0) + 1
    state["count"] = state.get("count", 0) + 1
    return state


def router(state):
    if state.get("error") is None:
        return "success"
    if state.get("retry_count", 0) >= 3:
        return "max_retries"
    return "retry"


def formatter(state):
    state["steps"].append("formatter")
    return state


def max_handler(state):
    state["steps"].append("max_retry_handler")
    return state


# Build graph (mirrors the real agent graph)
wf = StateGraph(TestState)
wf.add_node("generator", generator)
wf.add_node("executor", executor)
wf.add_node("formatter", formatter)
wf.add_node("max_handler", max_handler)

wf.set_entry_point("generator")
wf.add_edge("generator", "executor")
wf.add_edge("formatter", END)
wf.add_edge("max_handler", END)

wf.add_conditional_edges(
    "executor",
    router,
    {
        "success": "formatter",
        "retry": "generator",
        "max_retries": "max_handler",
    },
)

graph = wf.compile()

# Run it
print("Running test graph (should stop after 3 retries)...")
print("If this hangs or loops forever, that's the bug!\n")

result = graph.invoke({
    "count": 0,
    "retry_count": 0,
    "error": None,
    "steps": [],
})

print(f"Final retry_count: {result['retry_count']}")
print(f"Final count: {result['count']}")
print(f"Steps taken: {result['steps']}")
print(f"Total steps: {len(result['steps'])}")

if result['retry_count'] > 3:
    print("\n🚨 BUG CONFIRMED: retry_count exceeded MAX_RETRIES!")
    print(f"   Expected max 3, got {result['retry_count']}")
elif result['retry_count'] == 3:
    print("\n✅ Retry loop terminated correctly at MAX_RETRIES=3")
