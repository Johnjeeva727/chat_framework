from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from app.domain.schemas.tool_result_schema import ToolExecutionResult
from app.domain.services.intent_schema import IntentSchema


@dataclass
class LangGraphState:
    """
    Shared state object flowing across LangGraph nodes.
    Merged version: memory-aware + graph/RAG compatible.

    A2: Added user_id and org_id fields for dynamic user context propagation.
        - user_id  → JWT sub / user_id claim
        - org_id   → JWT org_id claim
    """

    # ==============================
    # INPUT
    # ==============================
    user_message: str

    # ==============================
    # TRACEABILITY
    # ==============================
    request_id: Optional[str] = None
    session_id: Optional[str] = None

    # ==============================
    # A2: USER CONTEXT (from JWT — never from request body)
    # ==============================
    user_id: Optional[str] = None   # JWT sub / user_id claim
    org_id: Optional[str] = None    # JWT org_id claim

    # ==============================
    # MEMORY / USER CONTEXT
    # ==============================
    session_memory: Dict[str, Any] = field(default_factory=dict)
    user_memory: Dict[str, Any] = field(default_factory=dict)

    employee_code: Optional[str] = None
    location: Optional[str] = None

    # ==============================
    # NLU OUTPUT
    # ==============================
    intent: Optional[IntentSchema] = None  # backward compatibility
    intents: List[IntentSchema] = field(default_factory=list)
    extracted_entities: Dict[str, Any] = field(default_factory=dict)

    # ==============================
    # ROUTING
    # ==============================
    selected_agents: List[str] = field(default_factory=list)
    route_tasks: Dict[str, List[str]] = field(default_factory=dict)
    routes: List[str] = field(default_factory=list)

    # ==============================
    # EXECUTION
    # ==============================
    intermediate_results: Dict[str, Any] = field(default_factory=dict)

    # MUST remain a list for graph/RAG compatibility
    tool_results: List[Dict[str, Any]] = field(default_factory=list)

    # ==============================
    # RESPONSE
    # ==============================
    answer: Optional[str] = None
    final_answer: Optional[str] = None
    final_context: Dict[str, Any] = field(default_factory=dict)

    # keep placeholders so ChatResponse.from_state does not break
    citations: List[Dict[str, Any]] = field(default_factory=list)
    formatted_response: Optional[Dict[str, Any]] = None
    follow_up_options: List[str] = field(default_factory=list)

    # ==============================
    # POLICY EXECUTION
    # ==============================
    policy_query_mode: Optional[str] = None
    structured_query_plan: Optional[Dict[str, Any]] = None
    structured_result: Optional[Dict[str, Any]] = None
    policy_hybrid_result: Optional[Dict[str, Any]] = None
    execution_warnings: List[str] = field(default_factory=list)

    # ==============================
    # DEBUG / METRICS
    # ==============================
    debug: Dict[str, Any] = field(default_factory=dict)
    metrics: Dict[str, Any] = field(default_factory=dict)

    # ==============================
    # PHASE 6 SESSION STATE
    # ==============================
    conversation_history: List[Dict[str, Any]] = field(default_factory=list)
    session_summary: Optional[str] = None

    # ==============================
    # ERROR / STATUS
    # ==============================
    error: Optional[str] = None
    execution_completed: bool = False

    # ==============================
    # TERMINAL / REFUSAL FLAGS
    # ==============================
    is_final: bool = False
    final_source: Optional[str] = None

    def set_error(self, message: str):
        self.error = message
        self.execution_completed = True

    def set_answer(self, answer: str):
        self.answer = answer
        self.execution_completed = True

    def set_final_answer(self, answer: str):
        self.final_answer = answer
        self.execution_completed = True

    def add_debug(self, key: str, value: Any):
        self.debug[key] = value

    def add_intermediate(self, key: str, value: Any):
        self.intermediate_results[key] = value

    def add_tool_result(self, tool_name: str, result: Any):
        """
        Keep tool_results as a list for graph merge / LLM context / RAG flow.
        """
        if not isinstance(self.tool_results, list):
            self.tool_results = []

        normalized = ToolExecutionResult.from_raw(tool_name, result)
        self.tool_results.append(normalized.model_dump())

    def clear_tool_results(self):
        self.tool_results = []

    def set_intents(self, intents: List[IntentSchema]):
        self.intents = intents
        if intents:
            self.intent = intents[0]

    def build_final_context(self):
        """
        This is the final context consumed by response synthesis / LLM layer.
        A2: user_id and org_id are now included in final_context for tool/service layers.
        """
        self.final_context = {
            "user_message": self.user_message,
            "conversation_history": self.conversation_history,
            "session_summary": self.session_summary,
            "session_memory": self.session_memory,
            "user_memory": self.user_memory,
            # A2: user context from JWT
            "user_id": self.user_id,
            "org_id": self.org_id,
            "intents": [
                i.dict() if hasattr(i, "dict") else str(i)
                for i in self.intents
            ],
            "tool_results": self.tool_results,
            "intermediate_results": self.intermediate_results,
            "answer": self.answer,
            "final_answer": self.final_answer,
            "policy_query_mode": self.policy_query_mode,
            "structured_query_plan": self.structured_query_plan,
            "structured_result": self.structured_result,
            "policy_hybrid_result": self.policy_hybrid_result,
            "execution_warnings": self.execution_warnings,
        }

        if self.tool_results and not self.final_answer:
            self.final_answer = str(self.tool_results)