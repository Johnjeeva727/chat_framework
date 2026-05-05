from fastapi import APIRouter, Query, Request
from typing import Optional

from app.domain.services.nlu_service import NLUService
from app.domain.langgraph.graph import LangGraphOrchestrator

router = APIRouter(prefix="/debug", tags=["Debug"])


@router.get("/nlu")
async def debug_nlu(
    request: Request,
    message: str = Query(..., min_length=1, description="User message to classify"),
    mode: Optional[str] = Query(None, description="Use 'graph' to return full execution"),
    # A1: Removed hardcoded demo employee defaults.
    # A2: Falls back to JWT emp_id when not explicitly supplied.
    employee_code: Optional[str] = Query(None, description="Employee code; defaults to JWT emp_id"),
):
    request_id = getattr(request.state, "request_id", None)

    # A2: Resolve all user context from JWT
    user = getattr(request.state, "user", None)
    if not employee_code and user:
        employee_code = getattr(user, "emp_id", None)

    user_id = getattr(user, "user_id", None) if user else None
    org_id = getattr(user, "department", None) if user else None

    # ================= NLU =================
    nlu = NLUService()
    intent = await nlu.classify(message)

    # ================= NLU ONLY MODE =================
    if mode != "graph":
        return {
            "high_level_intent": intent.high_level_intent,
            "intents": intent.intents,
            "sub_intents": intent.sub_intents,
            "confidence": intent.confidence,
            "extracted_entities": intent.extracted_entities,
        }

    # ================= GRAPH MODE =================
    orchestrator = LangGraphOrchestrator()

    try:
        state = await orchestrator.run(
            message=message,
            request_id=request_id,
            employee_code=employee_code,
            # A2: pass JWT context into orchestrator → state
            user_id=user_id,
            org_id=org_id,
        )

        return {
            "user_message": state.user_message,
            "request_id": state.request_id,
            "intent": state.intent.model_dump() if state.intent else None,
            "extracted_entities": state.extracted_entities,
            "routes": state.selected_agents,
            "route_tasks": state.route_tasks,
            "intermediate_results": state.intermediate_results,
            "answer": state.answer,
            "debug": state.debug,
            "error": state.error,
        }

    except Exception as e:
        return {
            "user_message": message,
            "request_id": request_id,
            "intent": intent.model_dump(),
            "extracted_entities": intent.extracted_entities,
            "routes": [],
            "route_tasks": {},
            "intermediate_results": {},
            "answer": None,
            "debug": {
                "phase": "graph_failed",
                "intent": intent.high_level_intent,
            },
            "error": str(e),
        }
