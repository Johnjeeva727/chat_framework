from app.infrastructure.cache.cache_keys import (
    build_cache_key,
    rag_key,
    embedding_key,
    tool_key,
    auth_key,
    rate_limit_key,
)


def test_build_cache_key():
    key = build_cache_key("tool", "leave_balance", employee="EMP001", month="2025-03")
    assert key == "tool:leave_balance:employee=EMP001:month=2025-03"


def test_rag_key_is_stable():
    k1 = rag_key("What is leave policy?")
    k2 = rag_key("What is leave policy?")
    assert k1 == k2
    assert k1.startswith("rag:")


def test_embedding_key_prefix():
    key = embedding_key("hello", "text-embedding-3-small")
    assert key.startswith("embed:text-embedding-3-small:")


def test_tool_key_prefix():
    key = tool_key("leave_balance", "EMP001")
    assert key.startswith("tool:leave_balance:EMP001")


def test_auth_key():
    assert auth_key("jwks:entra") == "auth:jwks:entra"


def test_rate_limit_key():
    assert rate_limit_key("chat", "EMP001") == "rate:chat:EMP001"