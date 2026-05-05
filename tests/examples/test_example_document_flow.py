from __future__ import annotations

import pytest

from app.domain.langgraph.state import LangGraphState
from app.domain.tools.init import register_tools
from app.orchestration.graph_builder import build_graph


@pytest.mark.asyncio
async def test_example_document_flow_is_wired_end_to_end():
    register_tools()
    graph = build_graph()

    state = LangGraphState(
        user_message="Can you show me the travel document?",
        selected_agents=["example_document_node"],
        route_tasks={"example_document_node": ["LOOKUP_EXAMPLE_DOCUMENT"]},
    )

    result = await graph.ainvoke(state)

    assert "Example flow result:" in (result.answer or "")
    assert result.intermediate_results["example_document_node"]["example_only"] is True
    assert result.tool_results[0]["tool"] == "example_document_lookup"
    assert result.tool_results[0]["result"]["match"]["title"] == "Travel Guide"
