from __future__ import annotations

from typing import Any

from openai import AsyncOpenAI

from app.core.settings import get_settings
from app.infrastructure.llm.base import BaseLLM


class OpenAILLM(BaseLLM):
    def __init__(
        self,
        temperature: float | None = None,
        max_retries: int | None = None,
    ) -> None:
        super().__init__()
        settings = get_settings()

        self.temperature = settings.llm_default_temperature if temperature is None else temperature
        self.model = settings.openai_model
        self.model_name = settings.openai_model

        client_kwargs = {
            "api_key": settings.openai_api_key,
        }
        if max_retries is not None:
            client_kwargs["max_retries"] = max_retries

        self.client = AsyncOpenAI(**client_kwargs)

    async def _generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        response_format: dict[str, Any] | None = None,
        temperature_override: float | None = None,
    ) -> str:
        messages = []

        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        else:
            messages.append(
                {"role": "system", "content": "You are an enterprise AI assistant."}
            )

        messages.append({"role": "user", "content": prompt})

        request_kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature_override is None else float(temperature_override),
        }

        if response_format is not None:
            request_kwargs["response_format"] = response_format

        response = await self.client.chat.completions.create(**request_kwargs)
        return response.choices[0].message.content or ""

    async def _generate_chat(
        self,
        messages: list[dict[str, str]],
        *,
        response_format: dict[str, Any] | None = None,
        temperature_override: float | None = None,
    ) -> str:
        request_kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature if temperature_override is None else float(temperature_override),
        }

        if response_format is not None:
            request_kwargs["response_format"] = response_format

        response = await self.client.chat.completions.create(**request_kwargs)
        return response.choices[0].message.content or ""
