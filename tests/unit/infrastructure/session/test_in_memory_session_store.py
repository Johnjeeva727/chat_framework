import pytest

from app.infrastructure.session.in_memory_session_store import InMemorySessionStore


@pytest.mark.asyncio
async def test_create_and_get_session():
    store = InMemorySessionStore()

    await store.create_session(
        session_id="s1",
        employee_code="E123",
        ttl_seconds=86400,
    )

    session = await store.get_session("s1")

    assert session is not None
    assert session["session_id"] == "s1"
    assert session["employee_code"] == "E123"
    assert session["history"] == []
    assert session["summary"] is None


@pytest.mark.asyncio
async def test_append_and_get_conversation_history():
    store = InMemorySessionStore()

    await store.create_session("s1", employee_code="E123", ttl_seconds=86400)

    await store.append_message("s1", "user", "Hello", ttl_seconds=86400)
    await store.append_message("s1", "assistant", "Hi there", ttl_seconds=86400)

    history = await store.get_conversation_history("s1", limit=10)

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Hello"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "Hi there"


@pytest.mark.asyncio
async def test_sliding_window_keeps_last_20_messages():
    store = InMemorySessionStore()

    await store.create_session("s1", employee_code="E123", ttl_seconds=86400)

    for i in range(25):
        await store.append_message("s1", "user", f"user-{i}", ttl_seconds=86400)

    history = await store.get_conversation_history("s1", limit=10)

    assert len(history) == 20
    assert history[0]["content"] == "user-5"
    assert history[-1]["content"] == "user-24"


@pytest.mark.asyncio
async def test_user_to_session_mapping_supports_multiple_sessions():
    store = InMemorySessionStore()

    await store.create_session("s1", employee_code="E123", ttl_seconds=86400)
    await store.create_session("s2", employee_code="E123", ttl_seconds=86400)

    sessions = await store.get_user_sessions("E123")

    assert len(sessions) == 2
    assert "s1" in sessions
    assert "s2" in sessions


@pytest.mark.asyncio
async def test_save_and_get_summary():
    store = InMemorySessionStore()

    await store.create_session("s1", employee_code="E123", ttl_seconds=86400)
    await store.save_summary("s1", "This is a summary", ttl_seconds=86400)

    summary = await store.get_summary("s1")

    assert summary == "This is a summary"


@pytest.mark.asyncio
async def test_clear_session_removes_mapping():
    store = InMemorySessionStore()

    await store.create_session("s1", employee_code="E123", ttl_seconds=86400)

    exists_before = await store.session_exists("s1")
    assert exists_before is True

    await store.clear_session("s1")

    exists_after = await store.session_exists("s1")
    sessions = await store.get_user_sessions("E123")

    assert exists_after is False
    assert "s1" not in sessions