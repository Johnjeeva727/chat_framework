"""
Graph Builder - register your custom domain nodes here.

To add a new node:
    1. Create your node function in app/orchestration/nodes/your_node.py
    2. Import it below and add to the `nodes` dict in build_graph()
"""
from __future__ import annotations

import asyncio
import copy
from typing import Awaitable, Callable, Dict

from app.domain.langgraph.state import LangGraphState
from app.orchestration.nodes.example_document_node import example_document_node
from app.orchestration.nodes.generic_node import generic_node
from app.orchestration.nodes.refusal_node import refusal_node
from app.orchestration.nodes.small_talk_node import small_talk_node

NodeFn = Callable[[LangGraphState], Awaitable[LangGraphState]]


class CompiledChatGraph:
    """Executes selected nodes in parallel and merges results."""

    def __init__(self, nodes: Dict[str, NodeFn]) -> None:
        self.nodes = nodes

    async def ainvoke(self, state: LangGraphState) -> LangGraphState:
        routes = state.selected_agents or ["generic_node"]

        if "refusal_node" in routes:
            routes = ["refusal_node"]

        state.routes = routes

        async def _run_node(route: str) -> LangGraphState:
            node_fn = self.nodes[route]
            node_state = copy.deepcopy(state)
            try:
                return await node_fn(node_state)
            except Exception as e:
                node_state.error = f"{route} failed: {str(e)}"
                return node_state

        results = await asyncio.gather(*[_run_node(route) for route in routes])

        for result_state in results:
            if getattr(result_state, "is_final", False):
                return result_state

        if not isinstance(state.tool_results, list):
            state.tool_results = []
        if not isinstance(state.intermediate_results, dict):
            state.intermediate_results = {}

        for result_state in results:
            if result_state.tool_results:
                state.tool_results.extend(result_state.tool_results)
            if result_state.intermediate_results:
                state.intermediate_results.update(result_state.intermediate_results)
            if getattr(result_state, "citations", None):
                if not isinstance(state.citations, list):
                    state.citations = []
                state.citations.extend(result_state.citations)
            if result_state.answer and not state.answer:
                state.answer = result_state.answer
            if result_state.debug:
                state.debug.update(result_state.debug)
            if getattr(result_state, "error", None):
                state.debug.setdefault("node_errors", []).append(result_state.error)

        state.execution_completed = True
        return state


def build_graph() -> CompiledChatGraph:
    # Register your domain nodes here:
    # from app.orchestration.nodes.my_node import my_node
    nodes: Dict[str, NodeFn] = {
        "refusal_node": refusal_node,
        "small_talk_node": small_talk_node,
        "generic_node": generic_node,
        # Example-only reference node. Safe to remove once your project
        # has its own domain routes.
        "example_document_node": example_document_node,
    }
    return CompiledChatGraph(nodes)


chat_graph = build_graph()
