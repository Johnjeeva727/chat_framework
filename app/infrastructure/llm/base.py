from __future__ import annotations

import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import httpx

from app.core.exceptions import CircuitOpenError
from app.observability.token_usage import (
    llm_request_token_budget,
    message_token_count,
    record_llm_token_usage,
    truncate_if_needed,
    truncate_messages_if_needed,
)

logger = logging.getLogger(__name__)


async def with_retry(func, max_attempts: int = 3, base_delay: float = 1.0):
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        try:
            return await func()
        except Exception as exc:
            if not _is_retriable_exception(exc) or attempt >= max_attempts - 1:
                raise
            delay = base_delay * (2 ** attempt)
            logger.warning(
                "llm_retry_attempt",
                extra={
                    "attempt": attempt + 1,
                    "max_attempts": max_attempts,
                    "delay_seconds": delay,
                    "error": str(exc),
                },
            )
            last_error = exc
            await asyncio.sleep(delay)
    if last_error is not None:
        raise last_error


def _is_retriable_exception(exc: Exception) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response is not None and exc.response.status_code == 429
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.RequestError)):
        return True

    if getattr(exc, "status_code", None) == 429:
        return True

    response = getattr(exc, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True

    lowered = str(exc).lower()
    return "429" in lowered or "rate limit" in lowered or "connection" in lowered


class BaseLLM(ABC):
    """
    Provider-agnostic LLM contract with retry and circuit breaker handling.
    """

    def __init__(self) -> None:
        self._failure_timestamps: list[float] = []
        self._circuit_open_until: float = 0.0

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        temperature_override: Optional[float] = None,
    ) -> str:
        self._check_circuit()
        safe_prompt = self._prepare_prompt(
            prompt=prompt,
            system_prompt=system_prompt,
            response_format=response_format,
        )
        try:
            result = await with_retry(
                lambda: self._generate(
                    safe_prompt,
                    system_prompt=system_prompt,
                    response_format=response_format,
                    temperature_override=temperature_override,
                )
            )
            self._record_token_usage(
                operation="generate",
                prompt=safe_prompt,
                system_prompt=system_prompt,
                response_format=response_format,
                completion=result,
            )
            self._record_success()
            return result
        except Exception as exc:
            self._record_failure(exc)
            raise

    async def generate_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        response_format: Optional[Dict[str, Any]] = None,
        temperature_override: Optional[float] = None,
    ) -> str:
        self._check_circuit()
        safe_messages = self._prepare_messages(
            messages=messages,
            response_format=response_format,
        )
        try:
            result = await with_retry(
                lambda: self._generate_chat(
                    safe_messages,
                    response_format=response_format,
                    temperature_override=temperature_override,
                )
            )
            self._record_chat_token_usage(
                operation="generate_chat",
                messages=safe_messages,
                response_format=response_format,
                completion=result,
            )
            self._record_success()
            return result
        except Exception as exc:
            self._record_failure(exc)
            raise

    @abstractmethod
    async def _generate(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
        temperature_override: Optional[float] = None,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    async def _generate_chat(
        self,
        messages: List[Dict[str, str]],
        *,
        response_format: Optional[Dict[str, Any]] = None,
        temperature_override: Optional[float] = None,
    ) -> str:
        raise NotImplementedError

    def _check_circuit(self) -> None:
        if time.monotonic() < self._circuit_open_until:
            raise CircuitOpenError()

    def _record_success(self) -> None:
        self._failure_timestamps.clear()
        self._circuit_open_until = 0.0

    def _record_failure(self, exc: Exception) -> None:
        now = time.monotonic()
        self._failure_timestamps = [ts for ts in self._failure_timestamps if now - ts <= 60.0]
        self._failure_timestamps.append(now)
        if len(self._failure_timestamps) >= 5:
            self._circuit_open_until = now + 30.0
            logger.error(
                "llm_circuit_opened",
                extra={"failure_count": len(self._failure_timestamps), "error": str(exc)},
            )

    def _resolved_model_name(self) -> str:
        for attr in ("model_name", "deployment", "deployment_name", "model"):
            value = getattr(self, attr, None)
            if value:
                return str(value)
        return "configured-llm"

    def _record_token_usage(
        self,
        *,
        operation: str,
        prompt: str,
        system_prompt: Optional[str],
        response_format: Optional[Dict[str, Any]],
        completion: str,
    ) -> None:
        messages = [
            {
                "role": "system",
                "content": system_prompt or "You are an enterprise AI assistant.",
            },
            {"role": "user", "content": prompt},
        ]
        if response_format is not None:
            messages.append(
                {
                    "role": "system",
                    "content": json.dumps(response_format, default=str),
                }
            )
        record_llm_token_usage(
            operation=operation,
            model_name=self._resolved_model_name(),
            messages=messages,
            completion=completion,
        )

    def _record_chat_token_usage(
        self,
        *,
        operation: str,
        messages: List[Dict[str, str]],
        response_format: Optional[Dict[str, Any]],
        completion: str,
    ) -> None:
        tracked_messages = list(messages)
        if response_format is not None:
            tracked_messages.append(
                {
                    "role": "system",
                    "content": json.dumps(response_format, default=str),
                }
            )
        record_llm_token_usage(
            operation=operation,
            model_name=self._resolved_model_name(),
            messages=tracked_messages,
            completion=completion,
        )

    def _prepare_prompt(
        self,
        *,
        prompt: str,
        system_prompt: Optional[str],
        response_format: Optional[Dict[str, Any]],
    ) -> str:
        # Assessment note:
        # - Semantic caching and conversation memory already exist upstream.
        # - Token counting already exists in app.observability.token_usage.
        # - The missing integration point is the shared LLM boundary, so every caller
        #   benefits from the same request-budget enforcement without duplicating logic.
        token_budget = llm_request_token_budget(self._resolved_model_name())
        if token_budget <= 0:
            return prompt

        overhead_messages = [
            {
                "role": "system",
                "content": system_prompt or "You are an enterprise AI assistant.",
            }
        ]
        if response_format is not None:
            overhead_messages.append(
                {
                    "role": "system",
                    "content": json.dumps(response_format, default=str),
                }
            )

        available_prompt_tokens = token_budget - message_token_count(
            overhead_messages,
            model_name=self._resolved_model_name(),
        )
        if available_prompt_tokens <= 0:
            return ""

        return truncate_if_needed(
            prompt,
            max_tokens=available_prompt_tokens,
            model_name=self._resolved_model_name(),
        )

    def _prepare_messages(
        self,
        *,
        messages: List[Dict[str, str]],
        response_format: Optional[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        token_budget = llm_request_token_budget(self._resolved_model_name())
        if token_budget <= 0:
            return list(messages)

        available_message_tokens = token_budget
        if response_format is not None:
            available_message_tokens -= message_token_count(
                [
                    {
                        "role": "system",
                        "content": json.dumps(response_format, default=str),
                    }
                ],
                model_name=self._resolved_model_name(),
            )

        if available_message_tokens <= 0:
            return []

        return truncate_messages_if_needed(
            list(messages),
            max_tokens=available_message_tokens,
            model_name=self._resolved_model_name(),
        )
