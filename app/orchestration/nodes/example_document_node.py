"""
Example-only orchestration node showing a full node -> tool -> client flow.

Safe to delete or replace in a real project.
"""
from __future__ import annotations

from app.domain.langgraph.state import LangGraphState
from app.domain.tools.tool_registry import tool_registry


async def example_document_node(state: LangGraphState) -> LangGraphState:
    """
    Example node pattern:
    1. Read the user message from state.
    2. Invoke a registered tool.
    3. Store structured intermediate and tool results.
    4. Set an answer that downstream layers can use as-is or refine.
    """

    query = state.user_message or ""
    result = await tool_registry.invoke("example_document_lookup", {"query": query})
    state.add_tool_result("example_document_lookup", result)

    match = result.get("match", {})
    title = match.get("title", "Unknown document")
    summary = match.get("summary", "No summary available.")

    state.intermediate_results["example_document_node"] = {
        "type": "example_document_lookup",
        "query": query,
        "document_title": title,
        "summary": summary,
        "example_only": True,
    }
    state.answer = (
        f"Example flow result: '{title}' matched your request. "
        f"Summary: {summary}"
    )
    return state
