from __future__ import annotations

from app.domain.langgraph.state import LangGraphState


def _contains_any(text: str, phrases: list[str]) -> bool:
    return any(phrase in text for phrase in phrases)


async def small_talk_node(state: LangGraphState) -> LangGraphState:
    """
    Respond to greetings and lightweight conversational prompts.

    Keep this friendly but framework-oriented so new projects can swap in
    their own voice without changing orchestration behavior.
    """

    text = (state.user_message or "").strip().lower()

    if _contains_any(text, ["hi", "hello", "hey", "good morning", "good evening"]):
        response = (
            "Hello! I'm ready to help. "
            "You can ask about your documents, workflows, tools, or any domain logic wired into this project."
        )
    elif _contains_any(text, ["how are you", "how's it going", "how are things"]):
        response = (
            "I'm doing well and ready to help. "
            "Tell me what you're building or what question you want this chatbot to handle."
        )
    elif _contains_any(text, ["thanks", "thank you", "thx"]):
        response = "You're welcome. If you want, we can keep going and shape the framework around your use case."
    else:
        response = (
            "Happy to help. "
            "Share your question or tell me what capability you want this project to support."
        )

    state.intermediate_results["small_talk_node"] = {
        "type": "small_talk",
        "message": response,
    }
    state.answer = response
    return state
