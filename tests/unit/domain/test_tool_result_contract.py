from app.api.schemas.chat_response import ChatResponse
from app.domain.langgraph.state import LangGraphState
from app.domain.schemas.citation_schema import Citation


def test_langgraph_state_add_tool_result_normalizes_contract():
    state = LangGraphState(user_message="show employee data")

    state.add_tool_result(
        "employee_data",
        {
            "employee_code": "EMP12345",
            "employees": [{"name": "Jane"}],
            "_citation": {"source_type": "mock_api", "api_name": "Example API"},
        },
    )

    assert len(state.tool_results) == 1

    tool_result = state.tool_results[0]
    assert tool_result["tool"] == "employee_data"
    assert tool_result["status"] == "success"
    assert tool_result["error"] is None
    assert tool_result["result"]["employee_code"] == "EMP12345"
    assert tool_result["metadata"]["has_citation"] is True


def test_chat_response_from_state_accepts_normalized_tool_results():
    state = LangGraphState(user_message="check leave balance")
    state.request_id = "req-1"
    state.session_id = "session-1"
    state.answer = "You have 8 days remaining."
    state.add_tool_result(
        "leave_balance",
        {"leave_balance": [{"balance": 8}], "_citation": {"source_type": "mock_api", "api_name": "Example API"}},
    )

    response = ChatResponse.from_state(state)

    assert response.response_text == "You have 8 days remaining."
    assert response.citations
    assert response.citations[0].api_name == "Example API"


def test_chat_response_prefers_finalized_state_citations_over_tool_result_citations():
    state = LangGraphState(
        user_message="What is the reimbursement amount for all the countries in the assignment duration of 12-24 months?"
    )
    state.answer = "Structured document answer"
    state.citations = [
        Citation(
            source_type="uploaded_document",
            source_id="onsite-relocation::chunk::9",
            document_name="Travel_Reimbursement_Guide.pdf",
            section="Assignment Duration",
            confidence=1.0,
        ).model_dump()
    ]
    state.tool_results = [
        {
            "tool": "example_lookup",
            "result": {
                "_citation": {
                    "source_type": "uploaded_document",
                    "source_id": "holiday-calendar::chunk::0",
                    "document_name": "Holiday Calendar 2026.xlsx",
                    "section": "Holiday Calendar",
                    "confidence": 0.4,
                }
            },
        }
    ]

    response = ChatResponse.from_state(state)

    assert len(response.citations) == 1
    assert response.citations[0].document_name == "Travel_Reimbursement_Guide.pdf"
