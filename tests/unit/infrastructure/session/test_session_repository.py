import pytest

from app.domain.memory.session_repository import SessionRepository
from app.infrastructure.session.in_memory_session_store import InMemorySessionStore


@pytest.mark.asyncio
async def test_get_or_create_session_creates_new_session():
    store = InMemorySessionStore()
    repo = SessionRepository(store=store, ttl_seconds=86400)

    result = await repo.get_or_create_session(session_id="s1", user_id="E123")

    assert result is True

    session = await store.get_session("s1")
    assert session is not None
    assert session["employee_code"] == "E123"


@pytest.mark.asyncio
async def test_append_user_and_assistant_messages():
    store = InMemorySessionStore()
    repo = SessionRepository(store=store, ttl_seconds=86400)

    await repo.get_or_create_session(session_id="s1", user_id="E123")
    await repo.append_user_message("s1", "What is my leave balance?")
    await repo.append_assistant_message("s1", "Your leave balance is 8 days.")

    history = await repo.get_history("s1", limit=10)

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"


@pytest.mark.asyncio
async def test_get_user_sessions_returns_multiple_sessions():
    store = InMemorySessionStore()
    repo = SessionRepository(store=store, ttl_seconds=86400)

    await repo.get_or_create_session(session_id="s1", user_id="E123")
    await repo.get_or_create_session(session_id="s2", user_id="E123")

    sessions = await repo.get_user_sessions("E123")

    assert len(sessions) == 2
    assert "s1" in sessions
    assert "s2" in sessions


@pytest.mark.asyncio
async def test_save_and_load_summary():
    store = InMemorySessionStore()
    repo = SessionRepository(store=store, ttl_seconds=86400)

    await repo.get_or_create_session(session_id="s1", user_id="E123")
    await repo.save_summary("s1", "Summary text")

    summary = await repo.get_summary("s1")

    assert summary == "Summary text"