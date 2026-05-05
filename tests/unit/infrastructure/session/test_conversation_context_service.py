import pytest

from app.domain.memory.conversation_context_service import ConversationContextService
from app.domain.memory.session_repository import SessionRepository
from app.infrastructure.session.in_memory_session_store import InMemorySessionStore


@pytest.mark.asyncio
async def test_save_turn_persists_both_user_and_assistant_messages():
    store = InMemorySessionStore()
    repo = SessionRepository(store=store, ttl_seconds=86400)
    service = ConversationContextService(repo)

    await repo.get_or_create_session(session_id="s1", user_id="E123")

    await service.save_turn(
        session_id="s1",
        user_message="Hello",
        assistant_message="Hi",
    )

    history = await service.load_history("s1", limit=10)

    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "Hello"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "Hi"


@pytest.mark.asyncio
async def test_maybe_update_summary_creates_placeholder_when_history_is_long():
    store = InMemorySessionStore()
    repo = SessionRepository(store=store, ttl_seconds=86400)
    service = ConversationContextService(repo)

    await repo.get_or_create_session(session_id="s1", user_id="E123")

    history = []
    for i in range(20):
        history.append({"role": "user", "content": f"msg-{i}"})

    await service.maybe_update_summary("s1", history)

    summary = await service.load_summary("s1")

    assert summary is not None
    assert "Recent user asks:" in summary
