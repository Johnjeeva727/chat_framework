from __future__ import annotations

from openai import AsyncAzureOpenAI
from app.infrastructure.llm.base import BaseLLM
from app.core.settings import get_settings


class AzureOpenAILLM(BaseLLM):

    def __init__(
        self,
        temperature: float | None = None,
        max_retries: int | None = None,
    ):
        super().__init__()
        settings = get_settings()

        self.temperature = (
            temperature
            if temperature is not None
            else float(getattr(settings, "llm_default_temperature", 0.1))
        )

        client_kwargs = {
            "azure_endpoint": settings.azure_openai_endpoint,
            "api_key": settings.azure_openai_api_key,
            "api_version": settings.azure_openai_api_version,
        }

        if max_retries is not None:
            client_kwargs["max_retries"] = max_retries

        self.client = AsyncAzureOpenAI(**client_kwargs)
        self.deployment = settings.azure_openai_deployment
        self.model_name = settings.azure_openai_deployment

    # ==============================
    # SIMPLE GENERATION
    # ==============================
    async def _generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        response_format: dict | None = None,
        temperature_override: float | None = None,
    ) -> str:

        request_kwargs = {
            "model": self.deployment,
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt or "You are an enterprise AI assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": self.temperature if temperature_override is None else float(temperature_override),
        }

        if response_format is not None:
            request_kwargs["response_format"] = response_format

        response = await self.client.chat.completions.create(**request_kwargs)

        return response.choices[0].message.content

    # ==============================
    # CHAT GENERATION (🔥 REQUIRED FIX)
    # ==============================
    async def _generate_chat(
        self,
        messages: list[dict],
        *,
        response_format: dict | None = None,
        temperature_override: float | None = None,
    ) -> str:

        request_kwargs = {
            "model": self.deployment,
            "messages": messages,
            "temperature": self.temperature if temperature_override is None else float(temperature_override),
        }

        if response_format is not None:
            request_kwargs["response_format"] = response_format

        response = await self.client.chat.completions.create(**request_kwargs)

        return response.choices[0].message.content
