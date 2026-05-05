from __future__ import annotations

import logging
import time
from collections import defaultdict
from typing import Dict, List

from app.core.metrics import observe_routing_decision
from app.domain.langgraph.state import LangGraphState
from app.domain.services.routing_arbitrator import RoutingArbitrator

logger = logging.getLogger(__name__)


class RouterNode:
    """
    Maps intents to framework nodes.
    Supports multi-intent routing.
    """

    def __init__(self) -> None:
        self.intent_count = defaultdict(int)
        self.arbitrator = RoutingArbitrator()
        self.intent_route_map: Dict[str, str] = {
            "OUT_OF_SCOPE": "refusal_node",
            "SMALL_TALK": "small_talk_node",
        }

    async def route(self, state: LangGraphState) -> LangGraphState:
        start = time.perf_counter()
        try:
            if not state.intents and not state.intent:
                state.set_error("No intent found")
                return state

            intents: List[str] = []
            sub_intents: Dict[str, List[str]] = {}

            if state.intents:
                for intent_obj in state.intents:
                    if not intent_obj:
                        continue
                    high_level = getattr(intent_obj, "high_level_intent", None)
                    if high_level:
                        intents.append(high_level)
                    nested_intents = getattr(intent_obj, "intents", None) or []
                    intents.extend([i for i in nested_intents if i])
                    nested_sub_intents = getattr(intent_obj, "sub_intents", None) or {}
                    for key, value in nested_sub_intents.items():
                        if isinstance(value, str):
                            value = [value]
                        if not isinstance(value, list):
                            value = []
                        sub_intents.setdefault(key, [])
                        sub_intents[key].extend(value)

            if state.intent:
                high_level = getattr(state.intent, "high_level_intent", None)
                if high_level:
                    intents.append(high_level)
                nested_intents = getattr(state.intent, "intents", None) or []
                intents.extend([i for i in nested_intents if i])
                nested_sub_intents = getattr(state.intent, "sub_intents", None) or {}
                for key, value in nested_sub_intents.items():
                    if isinstance(value, str):
                        value = [value]
                    if not isinstance(value, list):
                        value = []
                    sub_intents.setdefault(key, [])
                    sub_intents[key].extend(value)

            intents.extend(list(sub_intents.keys()))
            intents = list(dict.fromkeys([i for i in intents if i]))

            cleaned_sub_intents: Dict[str, List[str]] = {}
            for key, values in sub_intents.items():
                cleaned_sub_intents[key] = list(dict.fromkeys(values or []))

            sub_intents = cleaned_sub_intents
            original_intents = list(intents)
            original_sub_intents = dict(sub_intents)

            if not intents and not sub_intents:
                state.selected_agents = ["generic_node"]
                state.route_tasks = {"generic_node": ["GENERAL_QUERY"]}
                state.routes = ["generic_node"]
                state.add_debug("router_fallback", "no_intents_or_sub_intents")
                return state

            if not intents and sub_intents:
                intents = list(sub_intents.keys())

            if not intents:
                state.set_error("No valid intents extracted")
                return state

            arbitration = self.arbitrator.arbitrate(
                user_message=state.user_message,
                intents=intents,
                sub_intents=sub_intents,
                confidence=getattr(state.intent, "confidence", None),
            )
            intents = arbitration.final_intents
            sub_intents = arbitration.final_sub_intents

            routes: List[str] = []
            route_tasks: Dict[str, List[str]] = {}

            for intent in intents:
                self.intent_count[intent] += 1
                route = self.intent_route_map.get(intent, "generic_node")

                if route not in routes:
                    routes.append(route)

                tasks = sub_intents.get(intent, [])
                if isinstance(tasks, str):
                    tasks = [tasks]
                if not isinstance(tasks, list):
                    tasks = []
                if not tasks:
                    tasks = [] if route == "refusal_node" else ["GENERAL_QUERY"]
                tasks = list(dict.fromkeys(tasks))

                if route not in route_tasks:
                    route_tasks[route] = []
                route_tasks[route].extend(tasks)
                route_tasks[route] = list(dict.fromkeys(route_tasks[route]))

            state.selected_agents = routes
            state.route_tasks = route_tasks
            state.routes = routes

            state.add_debug(
                "router",
                {
                    "intents": intents,
                    "sub_intents": sub_intents,
                    "routes": routes,
                    "route_tasks": route_tasks,
                    "intent_count": dict(self.intent_count),
                },
            )
            state.add_debug("routing_arbitration", arbitration.model_dump())
            state.add_debug("routed_to", routes)
            state.add_debug("routes", routes)
            state.add_debug("route_tasks", route_tasks)
            state.add_intermediate(
                "routing_arbitration",
                {
                    "original_nlu_intents": original_intents,
                    "original_nlu_sub_intents": original_sub_intents,
                    "arbitration_decision": arbitration.routing_class,
                    "override_reason": arbitration.override_reason,
                    "generic_avoided_reason": arbitration.generic_avoided_reason,
                    "hybrid_reason": arbitration.hybrid_reason,
                    "used_existing_nlu": arbitration.used_existing_nlu,
                    "final_selected_nodes": routes,
                    "final_route_tasks": route_tasks,
                },
            )
            execution_time_ms = int((time.perf_counter() - start) * 1000)
            observe_routing_decision(arbitration.routing_class, arbitration.override_reason)
            logger.info(
                "routing_decision",
                extra={
                    "request_id": getattr(state, "request_id", None),
                    "session_id": getattr(state, "session_id", None),
                    "user_id": getattr(state, "user_id", None),
                    "intent": intents,
                    "sub_intent": sub_intents,
                    "routing_decision": arbitration.routing_class,
                    "override_reason": arbitration.override_reason,
                    "generic_avoided_reason": arbitration.generic_avoided_reason,
                    "hybrid_reason": arbitration.hybrid_reason,
                    "selected_nodes": routes,
                    "execution_time_ms": execution_time_ms,
                    "confidence_scores": {"nlu": getattr(state.intent, "confidence", None)},
                },
            )

            return state

        except Exception as e:
            logger.exception(
                "routing_error",
                extra={
                    "request_id": getattr(state, "request_id", None),
                    "session_id": getattr(state, "session_id", None),
                    "user_id": getattr(state, "user_id", None),
                    "fallback_reason": "router_exception",
                },
            )
            state.set_error(str(e))
            return state
