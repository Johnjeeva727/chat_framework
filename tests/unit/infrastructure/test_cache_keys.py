from app.infrastructure.cache.cache_keys import build_cache_key


def test_build_cache_key_without_parts():
    key = build_cache_key(namespace="rag", identifier="policy")
    assert key == "rag:policy"


def test_build_cache_key_with_parts_is_deterministic():
    key1 = build_cache_key(
        namespace="rag",
        identifier="policy",
        employee_code="E123",
        query="leave policy",
    )
    key2 = build_cache_key(
        namespace="rag",
        identifier="policy",
        query="leave policy",
        employee_code="E123",
    )

    assert key1 == key2
    assert "employee_code=E123" in key1
    assert "query=leave policy" in key1