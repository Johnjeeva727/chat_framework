from __future__ import annotations

from app.domain.langgraph.state import LangGraphState


async def summarizer_node(state: LangGraphState) -> LangGraphState:
    history = state.conversation_history or []
    if history:
        state.answer = "\n".join(
            f"{item.get('role', 'unknown')}: {item.get('content', '')}".strip()
            for item in history
        ).strip()
    else:
        state.answer = state.answer or "No conversation content available to summarize."
    return state
