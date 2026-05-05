# app/infrastructure/llm/bedrock.py placeholder
from __future__ import annotations

from typing import Any

from app.infrastructure.llm.base import BaseLLM


class BedrockLLM(BaseLLM):
    """
    Phase 5 scaffold.

    We keep the class and factory path ready so future teams can implement
    Bedrock properly without changing callers. For now, fail clearly if selected.
    """

    def __init__(
        self,
        temperature: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        super().__init__()
        self.temperature = 0.3 if temperature is None else temperature
        self.max_retries = max_retries

    async def _generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        response_format: dict[str, Any] | None = None,
        temperature_override: float | None = None,
    ) -> str:
        raise NotImplementedError(
            "BedrockLLM is registered for provider abstraction, "
            "but the concrete AWS Bedrock integration is not implemented yet."
        )

    async def _generate_chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_format: dict[str, Any] | None = None,
        temperature_override: float | None = None,
    ) -> str:
        raise NotImplementedError(
            "BedrockLLM is registered for provider abstraction, "
            "but the concrete AWS Bedrock integration is not implemented yet."
        )
