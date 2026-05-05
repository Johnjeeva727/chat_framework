from app.domain.services.redaction_service import RedactionService


def test_redaction_service_masks_response_and_nested_fields():
    service = RedactionService()

    payload = {
        "request_id": "req-123",
        "session_id": "session-123",
        "user_message": "My email is jane.doe@example.com and my phone is +91 98765 43210",
        "response_text": "Reach me at jane.doe@example.com with employee code EMP12345.",
        "response": "Employee EMP12345 can be contacted at jane.doe@example.com.",
        "structured_payload": {
            "employee_code": "EMP12345",
            "contacts": [{"email": "jane.doe@example.com", "phone": "+91 98765 43210"}],
        },
        "debug": {
            "intermediate_results": {
                "tool_result": {
                    "ticketId": "INC123456",
                    "employee_code": "EMP12345",
                }
            }
        },
    }

    result = service.redact_payload(payload)

    assert result.redacted is True
    assert result.payload["request_id"] == "req-123"
    assert result.payload["session_id"] == "session-123"
    assert result.payload["response_text"] == "Reach me at j*******@example.com with employee code EMP***45."
    assert result.payload["response"] == "Employee EMP***45 can be contacted at j*******@example.com."
    assert result.payload["structured_payload"]["employee_code"] == "EMP***45"
    assert result.payload["structured_payload"]["contacts"][0]["email"] == "j*******@example.com"
    assert result.payload["structured_payload"]["contacts"][0]["phone"] == "+** ***** *3210"
    assert result.payload["debug"]["intermediate_results"]["tool_result"]["ticketId"] == "INC**3456"


def test_redaction_service_reports_decisions():
    service = RedactionService()

    result = service.redact_payload(
        {
            "response_text": "Contact me at alice@example.com or +1 555 111 2222 about EMP5678",
        }
    )

    decisions = {decision.rule: decision for decision in result.decisions}

    assert decisions["email"].applied is True
    assert decisions["phone"].applied is True
    assert decisions["employee_identifier"].applied is True


def test_redaction_service_fully_redacts_high_risk_financial_values():
    service = RedactionService()

    result = service.redact_payload(
        {
            "structured_payload": {
                "bankAccountNumber": "1234567890123456",
                "panNumber": "ABCDE1234F",
                "ifscCode": "ICIC0001234",
            }
        }
    )

    assert result.payload["structured_payload"]["bankAccountNumber"] == "************3456"
    assert result.payload["structured_payload"]["panNumber"] == "******234F"
    assert result.payload["structured_payload"]["ifscCode"] == "*******1234"


def test_redaction_service_skips_masking_policy_outputs():
    service = RedactionService()

    payload = {
        "domain": "POLICY",
        "response_text": "Allowance table for Poland shows 1234567890123456 and contact jane.doe@example.com.",
        "structured_payload": {
            "type": "policy_response",
            "tables": [
                {
                    "table_type": "policy_data_table",
                    "rows": [{"country": "Poland", "amount": "1234567890123456"}],
                }
            ],
        },
    }

    result = service.redact_payload(payload)

    assert result.redacted is False
    assert result.payload["response_text"] == payload["response_text"]
    assert result.payload["structured_payload"] == payload["structured_payload"]


def test_redaction_service_skips_masking_emergency_contact_outputs():
    service = RedactionService()

    payload = {
        "response_text": "Emergency contact Jane Doe can be reached at jane.doe@example.com or +91 98765 43210.",
        "structured_payload": {
            "contacts": [
                {"name": "Jane Doe", "email": "jane.doe@example.com", "phone": "+91 98765 43210"}
            ],
            "count": 1,
        },
        "sources": [
            {
                "api_endpoint": "/api/integration/hris/employee/getEmergencyContacts",
            }
        ],
    }

    result = service.redact_payload(payload)

    assert result.redacted is False
    assert result.payload["response_text"] == payload["response_text"]
    assert result.payload["structured_payload"] == payload["structured_payload"]
