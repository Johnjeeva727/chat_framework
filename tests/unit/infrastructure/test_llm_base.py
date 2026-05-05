import httpx
import pytest

from app.core.settings import get_settings
from app.core.exceptions import CircuitOpenError
from app.infrastructure.llm.base import BaseLLM


class FakeLLM(BaseLLM):
    def __init__(self, failures):
        super().__init__()
        self.failures = list(failures)
        self.calls = 0
        self.last_prompt = None
        self.last_messages = None
        self.model_name = "gpt-4o-mini"

    async def _generate(self, prompt: str, *, system_prompt=None, response_format=None, temperature_override=None) -> str:
        self.calls += 1
        self.last_prompt = prompt
        if self.failures:
            exc = self.failures.pop(0)
            if exc is not None:
                raise exc
        return "ok"

    async def _generate_chat(self, messages, *, response_format=None, temperature_override=None) -> str:
        self.last_messages = messages
        return await self._generate("chat", response_format=response_format, temperature_override=temperature_override)


def _http_429_error() -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://example.com")
    response = httpx.Response(429, request=request)
    return httpx.HTTPStatusError("rate limited", request=request, response=response)


@pytest.mark.asyncio
async def test_generate_retries_on_429():
    llm = FakeLLM([_http_429_error(), _http_429_error(), None])
    result = await llm.generate("hello")
    assert result == "ok"
    assert llm.calls == 3


@pytest.mark.asyncio
async def test_generate_does_not_retry_non_retriable():
    llm = FakeLLM([ValueError("boom")])
    with pytest.raises(ValueError):
        await llm.generate("hello")
    assert llm.calls == 1


@pytest.mark.asyncio
async def test_circuit_opens_after_consecutive_failures():
    llm = FakeLLM([ValueError("boom")] * 6)

    for _ in range(5):
        with pytest.raises(ValueError):
            await llm.generate("hello")

    with pytest.raises(CircuitOpenError):
        await llm.generate("hello")


@pytest.mark.asyncio
async def test_generate_truncates_prompt_to_configured_budget():
    settings = get_settings()
    original_max_input = settings.llm_max_input_tokens
    original_reserved_output = settings.llm_reserved_output_tokens
    try:
        settings.llm_max_input_tokens = 12
        settings.llm_reserved_output_tokens = 4
        llm = FakeLLM([None])

        await llm.generate("one two three four five six seven eight")

        assert llm.last_prompt is not None
        assert llm.last_prompt != "one two three four five six seven eight"
    finally:
        settings.llm_max_input_tokens = original_max_input
        settings.llm_reserved_output_tokens = original_reserved_output


@pytest.mark.asyncio
async def test_generate_chat_trims_older_messages_to_fit_budget():
    settings = get_settings()
    original_max_input = settings.llm_max_input_tokens
    original_reserved_output = settings.llm_reserved_output_tokens
    try:
        settings.llm_max_input_tokens = 50
        settings.llm_reserved_output_tokens = 4
        llm = FakeLLM([None])

        await llm.generate_chat(
            [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "alpha beta gamma delta epsilon"},
                {"role": "assistant", "content": "zeta eta theta iota kappa"},
                {"role": "user", "content": "latest follow up question"},
            ]
        )

        assert llm.last_messages is not None
        assert llm.last_messages[-1]["content"] == "latest follow up question"
        assert len(llm.last_messages) < 4
    finally:
        settings.llm_max_input_tokens = original_max_input
        settings.llm_reserved_output_tokens = original_reserved_output
