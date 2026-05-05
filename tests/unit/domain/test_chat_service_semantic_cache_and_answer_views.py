from __future__ import annotations

import pytest

from app.domain.langgraph.state import LangGraphState
from app.domain.services.chat_service import ChatService
from app.infrastructure.cache.request_cache_policy import CacheClass, CacheDecision
from app.metrics.providers import InMemoryMetricsProvider
from app.semantic_cache.service import SemanticCacheLookup


class DummyLLM:
    async def generate(self, prompt: str, **kwargs) -> str:
        return "llm-response"


class StubFormatterService:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def default_mode(self) -> str:
        return "concise"

    def apply_on_cache_hit(self) -> bool:
        return True

    def apply_default_mode(self) -> bool:
        return False

    async def format(self, *, answer: str, mode: str, state=None):
        self.calls.append(mode)
        return f"{mode.upper()}: {answer}", True


class FakeRequestCacheService:
    def __init__(self, decision: CacheDecision, cached_payload=None) -> None:
        self._decision = decision
        self._cached_payload = cached_payload
        self.saved_payload = None

    def classify(self, *, message: str, user_id: str | None, org_id: str | None, route: str = "chat"):
        return self._decision

    async def get(self, decision: CacheDecision):
        return self._cached_payload

    async def set(self, decision: CacheDecision, value):
        self.saved_payload = value
        return True


class FakeSemanticCacheService:
    def __init__(self, lookup: SemanticCacheLookup, skip_reason: str | None = None) -> None:
        self._lookup = lookup
        self._skip_reason = skip_reason
        self.store_calls: list[dict] = []
        self.lookup_calls: list[dict] = []

    def skip_reason_for(self, *, query: str, cache_class: str | None, cacheable: bool, bypass_reason: str | None = None):
        return self._skip_reason

    def record_skip(self, *, reason: str, cache_class: str | None = None) -> None:
        return None

    async def lookup(self, *, query: str, scope: str, context_signature: str | None = None):
        self.lookup_calls.append(
            {"query": query, "scope": scope, "context_signature": context_signature}
        )
        return self._lookup

    async def store(self, **kwargs):
        self.store_calls.append(kwargs)
        return True


class SemanticCacheOnlyChatService(ChatService):
    async def run_orchestrated_chat(self, *args, **kwargs):
        raise AssertionError("run_orchestrated_chat should not be called on semantic cache hit")


class FinalizingChatService(ChatService):
    async def run_orchestrated_chat(self, *args, **kwargs):
        state = LangGraphState(
            user_message=kwargs["message"],
            request_id=kwargs.get("request_id"),
            session_id=kwargs.get("session_id"),
            user_id=kwargs.get("user_id"),
            org_id=kwargs.get("org_id"),
            selected_agents=["generic_node"],
        )
        state.answer = "Base policy answer"
        return state


class ExactStructuredResponseChatService(ChatService):
    async def run_orchestrated_chat(self, *args, **kwargs):
        state = LangGraphState(
            user_message=kwargs["message"],
            request_id=kwargs.get("request_id"),
            session_id=kwargs.get("session_id"),
            user_id=kwargs.get("user_id"),
            org_id=kwargs.get("org_id"),
            selected_agents=["generic_node"],
        )
        state.answer = "The reimbursement amount for Poland for 12-24 months is PLN 2,000."
        state.tool_results = [
            {
                "tool": "example_lookup",
                "result": {
                    "success": True,
                    "value": "2000 PLN",
                },
            }
        ]
        return state


def test_answer_view_resolution_prefers_user_memory_over_request_and_default():
    formatter = StubFormatterService()
    service = ChatService(
        llm=DummyLLM(),
        answer_formatter_service=formatter,
    )
    state = LangGraphState(user_message="hello")
    state.user_memory = {"preferred_response_style": "detailed"}

    mode, source = service._resolve_answer_view(
        requested_answer_view="concise",
        state=state,
    )

    assert mode == "detailed"
    assert source == "user_memory"


@pytest.mark.asyncio
async def test_process_orchestrated_chat_returns_semantic_cache_hit_without_running_flow():
    decision = CacheDecision(
        cache_class=CacheClass.ORG,
        cache_key="cache:org:ORG:abc",
        ttl_seconds=300,
    )
    formatter = StubFormatterService()
    service = SemanticCacheOnlyChatService(
        llm=DummyLLM(),
        request_cache_service=FakeRequestCacheService(decision=decision, cached_payload=None),
        semantic_cache_service=FakeSemanticCacheService(
            lookup=SemanticCacheLookup(
                hit=True,
                entry={
                    "response_payload": {
                        "answer_raw": "Base shared answer",
                        "answer_views": {"concise": "Short shared answer"},
                        "citations": [],
                    }
                },
                similarity_score=0.98,
                lookup_latency_ms=8.5,
            ),
        ),
        metrics_provider=InMemoryMetricsProvider(),
        answer_formatter_service=formatter,
    )

    state = await service.process_orchestrated_chat(
        message="show leave policy",
        request_id="req-1",
        user_id="user-1",
        org_id="ORG",
        session_id="sess-1",
        answer_view="concise",
    )

    assert state.answer == "CONCISE: Base shared answer"
    assert state.metrics["cache"]["provider"] == "semantic"
    assert state.metrics["cache"]["hit"] is True
    assert state.metrics["cache"]["score"] == pytest.approx(0.98)
    assert state.metrics["answer_view"]["from_cache"] is True
    assert state.metrics["answer_view"]["applied"] is True
    assert state.debug["phase"] == "orchestrated_chat_semantic_cache_hit"
    assert formatter.calls == ["concise"]


@pytest.mark.asyncio
async def test_process_orchestrated_chat_formats_request_cache_hit_response():
    decision = CacheDecision(
        cache_class=CacheClass.ORG,
        cache_key="cache:org:ORG:def",
        ttl_seconds=300,
    )
    formatter = StubFormatterService()
    service = ChatService(
        llm=DummyLLM(),
        request_cache_service=FakeRequestCacheService(
            decision=decision,
            cached_payload={
                "answer_raw": "Base request-cached answer",
                "answer_views": {"concise": "Older concise answer"},
                "citations": [],
                "token_usage": {"total_tokens": 12},
                "response_metadata": {"origin_response_latency_ms": 500.0},
            },
        ),
        metrics_provider=InMemoryMetricsProvider(),
        answer_formatter_service=formatter,
    )

    state = await service.process_orchestrated_chat(
        message="show relocation policy",
        request_id="req-request-cache",
        user_id="user-1",
        org_id="ORG",
        answer_view="detailed",
    )

    assert state.answer == "DETAILED: Base request-cached answer"
    assert state.metrics["answer_view"]["from_cache"] is True
    assert state.metrics["answer_view"]["applied"] is True
    assert state.metrics["cache"]["provider"] == "request"
    assert formatter.calls == ["detailed"]


@pytest.mark.asyncio
async def test_process_orchestrated_chat_applies_answer_view_after_generation():
    formatter = StubFormatterService()
    service = FinalizingChatService(
        llm=DummyLLM(),
        metrics_provider=InMemoryMetricsProvider(),
        answer_formatter_service=formatter,
    )

    state = await service.process_orchestrated_chat(
        message="what is the relocation policy",
        request_id="req-2",
        answer_view="detailed",
    )

    assert state.answer == "DETAILED: Base policy answer"
    assert state.metrics["answer_view"]["mode"] == "detailed"
    assert state.metrics["answer_view"]["source"] == "request"
    assert formatter.calls == ["detailed"]


@pytest.mark.asyncio
async def test_process_orchestrated_chat_uses_semantic_cache_for_generic_queries():
    decision = CacheDecision(
        cache_class=CacheClass.ORG,
        cache_key="cache:org:ORG:structured",
        ttl_seconds=300,
    )
    semantic_cache = FakeSemanticCacheService(
        lookup=SemanticCacheLookup(
            hit=True,
            entry={"response_payload": {"answer_raw": "stale answer"}},
            similarity_score=0.99,
        ),
    )
    service = ExactStructuredResponseChatService(
        llm=DummyLLM(),
        request_cache_service=FakeRequestCacheService(decision=decision, cached_payload=None),
        semantic_cache_service=semantic_cache,
        metrics_provider=InMemoryMetricsProvider(),
        answer_formatter_service=StubFormatterService(),
    )

    state = await service.process_orchestrated_chat(
        message="can you tell me what is the reimbursement amount for Poland in the assignment 12-24 from onsite relocation policy",
        request_id="req-structured-skip",
        user_id="user-1",
        org_id="ORG",
        session_id="sess-1",
    )

    assert state.answer.startswith("The reimbursement amount for Poland")
    assert semantic_cache.lookup_calls
