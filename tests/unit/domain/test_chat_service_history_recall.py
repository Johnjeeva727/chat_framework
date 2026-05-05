import pytest

from app.domain.langgraph.state import LangGraphState
from app.domain.services.chat_service import ChatService


class DummyLLM:
    async def generate(self, prompt: str, **kwargs) -> str:
        return "llm-response"


@pytest.mark.asyncio
async def test_memory_aware_fallback_lists_exact_previous_user_questions():
    service = ChatService(llm=DummyLLM())
    history = [
        {"role": "user", "content": "what is my payroll"},
        {"role": "assistant", "content": "Payroll details"},
        {"role": "user", "content": "what is my attendance analytics"},
        {"role": "assistant", "content": "Attendance details"},
        {"role": "user", "content": "what all have i asked you in this convo"},
    ]

    response = await service._memory_aware_fallback(
        message="what all have i asked you in this convo",
        conversation_history=history,
        session_summary=None,
    )

    assert "Here are the previous questions you asked in this session:" in response
    assert "1. what is my payroll" in response
    assert "2. what is my attendance analytics" in response
    assert "what all have i asked you in this convo" not in response


def test_tool_results_bypass_reason_allows_policy_rag_results_for_cache():
    service = ChatService(llm=DummyLLM())

    reason = service._tool_results_bypass_reason(
        [{"tool": "policy_rag_search", "result": {"answer": "policy"}}]
    )

    assert reason is None


def test_tool_results_bypass_reason_allows_policy_structured_results_for_cache():
    service = ChatService(llm=DummyLLM())

    reason = service._tool_results_bypass_reason(
        [
            {"tool": "policy_rag_search", "result": {"answer": "policy", "has_answer": True, "source_count": 1}},
            {"tool": "policy_structured_analytics", "result": {"success": True, "answer": "The amount is 5000."}},
        ]
    )

    assert reason is None


def test_tool_results_bypass_reason_blocks_live_hr_it_tools():
    service = ChatService(llm=DummyLLM())

    reason = service._tool_results_bypass_reason(
        [{"tool": "payroll_data", "result": {"status": "EC2000"}}]
    )

    assert reason == "live_tool_results:payroll_data"


def test_response_cache_bypass_reason_blocks_policy_no_answer_results():
    service = ChatService(llm=DummyLLM())
    state = LangGraphState(user_message="holiday calendar")
    state.tool_results = [
        {
            "tool": "policy_rag_search",
            "result": {
                "answer": "I don't have specific information regarding the holiday calendar details.",
                "has_answer": False,
                "source_count": 2,
            },
        }
    ]
    state.answer = "I don't have specific information regarding the holiday calendar details."

    reason = service._response_cache_bypass_reason(state)

    assert reason == "policy_rag_no_answer"


def test_response_cache_bypass_reason_allows_policy_rag_no_answer_when_structured_answer_succeeds():
    service = ChatService(llm=DummyLLM())
    state = LangGraphState(user_message="relocation reimbursement")
    state.tool_results = [
        {
            "tool": "policy_rag_search",
            "result": {
                "answer": "I found potentially relevant information, but the match confidence is low.",
                "has_answer": False,
                "source_count": 0,
            },
        },
        {
            "tool": "policy_structured_analytics",
            "result": {
                "success": True,
                "answer": "The reimbursement amount is 5000.",
            },
        },
    ]
    state.answer = "The reimbursement amount is 5000."

    reason = service._response_cache_bypass_reason(state)

    assert reason is None


def test_response_cache_bypass_reason_blocks_known_no_answer_text():
    service = ChatService(llm=DummyLLM())
    state = LangGraphState(user_message="holiday calendar")
    state.answer = (
        "I don't have specific information regarding the holiday calendar details. "
        "Please refer to the official policy documents."
    )

    reason = service._response_cache_bypass_reason(state)

    assert reason == "no_answer_fallback"


class DummyRagResult:
    def __init__(self, answer: str, has_answer: bool = True, confidence: float = 0.9):
        self.answer = answer
        self.has_answer = has_answer
        self.confidence = confidence
        self.sources = []


class DummyRagService:
    def __init__(self, answer: str, has_answer: bool = True) -> None:
        self._result = DummyRagResult(answer=answer, has_answer=has_answer)

    async def answer(self, *args, **kwargs):
        return self._result


@pytest.mark.asyncio
async def test_finalize_state_response_prefers_rag_for_generic_queries():
    service = ChatService(llm=DummyLLM(), rag_service=DummyRagService("Grounded answer", has_answer=True))
    state = LangGraphState(
        user_message="What is the holiday policy in the uploaded excel?",
        selected_agents=["generic_node"],
        route_tasks={"generic_node": ["GENERAL_QUERY"]},
        conversation_history=[],
    )

    updated = await service.finalize_state_response(state=state, message=state.user_message)
    assert updated.answer == "Grounded answer"


@pytest.mark.asyncio
async def test_finalize_state_response_preserves_existing_answer():
    service = ChatService(llm=DummyLLM())
    state = LangGraphState(
        user_message="What is the reimbursement amount for all countries?",
        selected_agents=["generic_node"],
        route_tasks={"generic_node": ["GENERAL_QUERY"]},
        conversation_history=[],
    )
    state.answer = "Grouped summary by Country: Poland: 2000 PLN; China: 2000 CNY."
    state.tool_results = [
        {
            "tool": "example_lookup",
            "result": {
                "success": True,
                "answer": state.answer,
            },
        }
    ]

    updated = await service.finalize_state_response(state=state, message=state.user_message)

    assert updated.answer == state.answer
