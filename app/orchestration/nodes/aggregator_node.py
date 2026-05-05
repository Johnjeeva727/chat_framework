from __future__ import annotations

from datetime import datetime

from app.domain.langgraph.state import LangGraphState


async def aggregator_node(state: LangGraphState) -> LangGraphState:
    ordered_keys = [
        "small_talk_node",
        "generic_node",
    ]

    parts: list[str] = []

    for key in ordered_keys:
        value = state.intermediate_results.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())

    for key, value in state.intermediate_results.items():
        if key not in ordered_keys and isinstance(value, str) and value.strip():
            parts.append(value.strip())

    final_answer = "\n\n".join(parts).strip() or "No response generated."
    state.answer = final_answer

    # ============================================
    # PHASE 8: MEMORY INTELLIGENCE
    # ============================================

    session_memory = getattr(state, "session_memory", {}) or {}
    user_memory = getattr(state, "user_memory", {}) or {}

    # Always store core memory
    session_memory["last_response"] = final_answer
    session_memory["last_user_message"] = state.user_message
    session_memory["updated_at"] = str(datetime.utcnow())

    # Session memory update from routed tasks
    if state.route_tasks:
        for agent, tasks in state.route_tasks.items():
            normalized_agent = str(agent or "generic_node").replace("_node", "").upper()
            session_memory["last_agent"] = normalized_agent
            session_memory["current_domain"] = normalized_agent

            if tasks:
                session_memory["last_intent"] = tasks[0]
    else:
        # Fallback for generic / no-intent queries
        session_memory["last_agent"] = "GENERIC"
        session_memory["current_domain"] = "GENERIC"

    # Tool result memory
    if state.tool_results:
        session_memory["last_tool_result"] = state.tool_results[-1]

    # Lightweight session summary
    history = state.conversation_history or []
    if len(history) >= 5:
        summary = " | ".join(
            [f"{msg.get('role')}: {msg.get('content')}" for msg in history[-5:]]
        )
        session_memory["conversation_summary"] = summary

    # User memory learning
    message = state.user_message or ""
    if len(message.split()) < 6:
        user_memory["preferred_response_style"] = "concise"
    else:
        user_memory["preferred_response_style"] = "detailed"

    existing = set(user_memory.get("frequent_intents", []))
    if state.route_tasks:
        for tasks in state.route_tasks.values():
            existing.update(tasks)

    user_memory["frequent_intents"] = list(existing)
    user_memory["updated_at"] = str(datetime.utcnow())

    # Save back to state
    state.session_memory = session_memory
    state.user_memory = user_memory

    return state
