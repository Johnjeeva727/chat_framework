from __future__ import annotations

from app.domain.langgraph.state import LangGraphState


async def refusal_node(state: LangGraphState) -> LangGraphState:
    """
    Handle out-of-scope or disallowed requests as a terminal response.

    Projects can customize the wording here without changing the orchestration
    contract: set `state.answer`, mark `state.is_final`, and return.
    """

    response = (
        "I can't help with that request in this chat. "
        "Try rephrasing it, asking a framework-supported question, or routing it "
        "to the right team or system."
    )

    state.intermediate_results["refusal_node"] = {
        "type": "refusal",
        "reason": "out_of_scope_or_disallowed",
        "message": response,
    }
    state.answer = response
    state.is_final = True
    state.final_source = "refusal"
    return state
