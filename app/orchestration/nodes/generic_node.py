from __future__ import annotations

from app.domain.langgraph.state import LangGraphState


def _looks_like_history_reference(message: str) -> bool:
    text = (message or "").strip().lower()
    history_patterns = [
        "what i asked before",
        "what did i ask before",
        "what i asked you before",
        "what did i ask you before",
        "what did i ask previously",
        "what i asked previously",
        "what did i say before",
        "what did i say earlier",
        "what did we talk about",
        "what were we talking about",
        "what was my previous question",
        "previous question",
        "previous message",
        "earlier message",
        "last message",
        "last question",
        "remind me what i asked",
        "can you recall",
        "do you remember what i asked",
        "what did i ask u before",
        "what i asked u before",
    ]
    return any(pattern in text for pattern in history_patterns)


async def generic_node(state: LangGraphState) -> LangGraphState:
    """
    Generic fallback node for framework-safe orchestration.

    This node records what happened without forcing a final answer too early.
    That lets downstream services decide whether to use memory, RAG, or an LLM
    fallback based on the current project setup.
    """

    user_message = state.user_message or ""
    route_tasks = state.route_tasks.get("generic_node", [])

    if _looks_like_history_reference(user_message):
        state.intermediate_results["generic_node"] = {
            "type": "memory_reference",
            "tasks": route_tasks,
            "message": "Detected a history-reference request. Defer final phrasing to the memory-aware response layer.",
        }
        return state

    state.intermediate_results["generic_node"] = {
        "type": "general_query",
        "tasks": route_tasks,
        "message": "Generic route selected. Downstream response generation may use RAG, memory, tools, or LLM fallback.",
        "user_message": user_message,
    }
    return state
