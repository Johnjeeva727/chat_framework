import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


# -------------------------------
# BASIC FUNCTIONAL TESTS
# -------------------------------

def test_debug_nlu_basic_leave_query():
    response = client.get("/debug/nlu", params={"message": "How many leaves do I have?"})
    assert response.status_code == 200

    body = response.json()

    assert "high_level_intent" in body
    assert body["high_level_intent"] == "HR"


def test_debug_nlu_policy_query():
    response = client.get("/debug/nlu", params={"message": "Show leave policy"})
    assert response.status_code == 200

    body = response.json()

    assert body["high_level_intent"] in ["POLICY", "HR"]


def test_debug_nlu_small_talk():
    response = client.get("/debug/nlu", params={"message": "hello"})
    assert response.status_code == 200

    body = response.json()

    assert body["high_level_intent"] in ["SMALL_TALK", "GENERIC"]


def test_debug_nlu_it_ticket():
    response = client.get("/debug/nlu", params={"message": "Create ticket for laptop issue"})
    assert response.status_code == 200

    body = response.json()

    assert body["high_level_intent"] in ["IT", "HR", "GENERIC"]


# -------------------------------
# SUB INTENT TESTS
# -------------------------------

def test_sub_intent_leave_balance():
    response = client.get("/debug/nlu", params={"message": "Check my leave balance"})
    body = response.json()

    assert "sub_intents" in body
    assert isinstance(body["sub_intents"], dict)


def test_sub_intent_ticket_status():
    response = client.get("/debug/nlu", params={"message": "Check ticket status"})
    body = response.json()

    assert "sub_intents" in body
    assert isinstance(body["sub_intents"], dict)


def test_sub_intent_policy_download():
    response = client.get("/debug/nlu", params={"message": "Download leave policy pdf"})
    body = response.json()

    assert "sub_intents" in body


# -------------------------------
# MULTI INTENT TESTS
# -------------------------------

def test_multiple_intents():
    response = client.get(
        "/debug/nlu",
        params={"message": "leave balance and create ticket"}
    )

    body = response.json()

    assert "sub_intents" in body
    assert isinstance(body["sub_intents"], dict)


def test_multiple_domain_query():
    response = client.get(
        "/debug/nlu",
        params={"message": "leave policy and holiday calendar"}
    )

    body = response.json()

    assert "high_level_intent" in body


# -------------------------------
# ENTITY TESTS
# -------------------------------

def test_entities_field_exists():
    response = client.get("/debug/nlu", params={"message": "Apply leave tomorrow"})
    body = response.json()

    assert "extracted_entities" in body


def test_entities_default_empty():
    response = client.get("/debug/nlu", params={"message": "hello"})
    body = response.json()

    assert isinstance(body["extracted_entities"], dict)


# -------------------------------
# EDGE CASE TESTS
# -------------------------------

def test_empty_message():
    response = client.get("/debug/nlu", params={"message": ""})
    assert response.status_code == 422


def test_null_message():
    response = client.get("/debug/nlu", params={"message": None})
    assert response.status_code in [200, 422]


def test_missing_message_field():
    response = client.get("/debug/nlu", params={})
    assert response.status_code == 422


# -------------------------------
# LARGE INPUT TESTS
# -------------------------------

def test_large_input():
    text = "leave " * 1000

    response = client.get("/debug/nlu", params={"message": text})

    assert response.status_code == 200


# -------------------------------
# SPECIAL CHARACTER TESTS
# -------------------------------

def test_special_characters():
    response = client.get("/debug/nlu", params={"message": "@@@ leave ???"})
    assert response.status_code == 200


def test_numbers_in_message():
    response = client.get("/debug/nlu", params={"message": "ticket 123 status"})
    assert response.status_code == 200


# -------------------------------
# GENERIC FALLBACK TESTS
# -------------------------------

def test_generic_query():
    response = client.get("/debug/nlu", params={"message": "what is happening"})
    body = response.json()

    assert body["high_level_intent"] in ["GENERIC", "SMALL_TALK", "HR", "IT"]


# -------------------------------
# CONFIDENCE TESTS
# -------------------------------

def test_confidence_range():
    response = client.get("/debug/nlu", params={"message": "leave balance"})
    body = response.json()

    assert 0 <= body["confidence"] <= 1


# -------------------------------
# RESPONSE STRUCTURE TEST
# -------------------------------

def test_response_schema():
    response = client.get("/debug/nlu", params={"message": "leave balance"})
    body = response.json()

    assert isinstance(body, dict)

    assert "high_level_intent" in body
    assert "sub_intents" in body
    assert "confidence" in body
    assert "extracted_entities" in body