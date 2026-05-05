from __future__ import annotations

import logging
from typing import Dict, List, Optional

from app.domain.langgraph.state import LangGraphState
from app.domain.langgraph.router_node import RouterNode
from app.domain.services.nlu_service import NLUService
from app.orchestration.graph_builder import chat_graph

logger = logging.getLogger(__name__)


class LangGraphOrchestrator:
    def __init__(self) -> None:
        self.nlu = NLUService()
        self.router = RouterNode()
        self.graph = chat_graph

    async def run(
        self,
        message: str,
        request_id: str | None = None,
        employee_code: str | None = None,
        session_id: str | None = None,
        conversation_history: Optional[List[Dict]] = None,
        session_summary: Optional[str] = None,
        session_memory: dict | None = None,
        user_memory: dict | None = None,
        # A2: user_id and org_id flow from JWT (via chat route → chat_service → here)
        user_id: str | None = None,
        org_id: str | None = None,
    ) -> LangGraphState:

        state = LangGraphState(
            user_message=message,
            request_id=request_id,
            employee_code=employee_code,
            session_id=session_id,
            conversation_history=conversation_history or [],
            session_summary=session_summary,
            session_memory=session_memory or {},
            user_memory=user_memory or {},
            # A2: inject JWT-derived context into state from the very start
            user_id=user_id,
            org_id=org_id,
        )

        try:
            logger.info(
                "orchestration_started",
                extra={
                    "component": "Orchestrator",
                    "request_id": request_id,
                    "user_message": message,
                    "user_id": user_id,
                    "org_id": org_id,
                    "session_id": session_id,
                },
            )

            # ================= NLU =================
            intent = await self.nlu.classify(message)

            state.intent = intent
            state.extracted_entities = intent.extracted_entities or {}

            if hasattr(state, "set_intents"):
                state.set_intents([intent])
            else:
                state.intents = [intent]

            state.add_debug("phase", "orchestrator_execution")
            state.add_debug("intent", intent.dict())
            state.add_debug("history_length", len(state.conversation_history))
            state.add_debug("has_session_summary", bool(state.session_summary))
            # A2: include context in debug trace
            state.add_debug("user_id", user_id)
            state.add_debug("org_id", org_id)

            # ================= ROUTING =================
            state = await self.router.route(state)

            if not state.route_tasks:
                # refusal_node needs no tasks — do not override to generic_node
                if state.selected_agents == ["refusal_node"]:
                    state.route_tasks = {"refusal_node": []}
                    logger.info("[Orchestrator] Refusal node selected — skipping generic fallback")
                else:
                    logger.info("[Orchestrator] No tasks → forcing generic_node")
                    state.selected_agents = ["generic_node"]
                    state.route_tasks = {
                        "generic_node": ["GENERAL_QUERY"]
                    }

            state.add_debug("route_tasks", state.route_tasks)

            # ================= GRAPH EXECUTION =================
            state = await self.graph.ainvoke(state)

            # ================= VALIDATION =================
            if not getattr(state, "tool_results", None) and not getattr(state, "answer", None):
                logger.info("[Orchestrator] No tool results and no answer → fallback to LLM later")

            # M1 compatibility / final context build
            if hasattr(state, "build_final_context"):
                state.build_final_context()

            state.execution_completed = True
            logger.info("[Orchestrator] Execution completed")

        except Exception as e:
            logger.exception("[Orchestrator] Execution failed")

            # Do not break whole flow; let ChatService decide fallback
            state.set_error(str(e))
            state.execution_completed = False

        return state