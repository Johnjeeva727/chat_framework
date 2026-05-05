from __future__ import annotations

import json
import logging
import re
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    import tiktoken
except Exception:  # pragma: no cover - optional dependency fallback
    tiktoken = None

from app.core.settings import get_settings

logger = logging.getLogger(__name__)


@dataclass
class TokenUsageEvent:
    operation: str
    model_name: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "operation": self.operation,
            "model_name": self.model_name,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated": self.estimated,
        }


@dataclass
class TokenUsageSummary:
    request_id: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = True
    events: List[TokenUsageEvent] = field(default_factory=list)

    def add(self, event: TokenUsageEvent) -> None:
        self.prompt_tokens += event.prompt_tokens
        self.completion_tokens += event.completion_tokens
        self.total_tokens += event.total_tokens
        self.estimated = self.estimated and event.estimated
        self.events.append(event)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated": self.estimated,
            "cost_basis": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.total_tokens,
            },
            "events": [event.to_dict() for event in self.events],
        }


class _TokenUsageTracker:
    def __init__(self) -> None:
        self._encodings: Dict[str, Any] = {}

    def count_text(self, text: str, model_name: Optional[str] = None) -> int:
        if not text:
            return 0
        encoding = self.encoding_for(model_name)
        return len(encoding.encode(text))

    def count_messages(
        self,
        messages: List[Dict[str, Any]],
        model_name: Optional[str] = None,
    ) -> int:
        serialized = json.dumps(
            messages,
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )
        return self.count_text(serialized, model_name=model_name)

    def encoding_for(self, model_name: Optional[str] = None):
        return self._resolve_encoding(model_name)

    def decode_tokens(
        self,
        tokens: List[Any],
        model_name: Optional[str] = None,
    ) -> str:
        encoding = self.encoding_for(model_name)
        decode = getattr(encoding, "decode", None)
        if callable(decode):
            try:
                return str(decode(tokens))
            except Exception:
                logger.warning("token_decode_failed", extra={"model_name": model_name})
        return "".join(str(token) for token in tokens)

    def _resolve_encoding(self, model_name: Optional[str]):
        settings = get_settings()
        preferred_model = (
            model_name
            or getattr(settings, "token_count_model_name", None)
            or _llm_config_value("token_count_model")
            or settings.openai_model
        )
        cache_key = preferred_model or settings.token_tracking_encoding_name
        if cache_key in self._encodings:
            return self._encodings[cache_key]

        if tiktoken is None:
            encoding = _RegexEncoding()
        else:
            encoding = None
            for candidate in _token_model_candidates(model_name):
                try:
                    encoding = tiktoken.encoding_for_model(candidate)
                    break
                except Exception:
                    continue
            if encoding is None:
                try:
                    encoding = tiktoken.get_encoding(settings.token_tracking_encoding_name)
                except Exception as exc:
                    logger.warning(
                        "token_encoding_fallback",
                        extra={
                            "model_name": preferred_model,
                            "encoding_name": settings.token_tracking_encoding_name,
                            "error": str(exc),
                        },
                    )
                    encoding = _RegexEncoding()

        self._encodings[cache_key] = encoding
        return encoding


class _RegexEncoding:
    def encode(self, text: str) -> List[str]:
        return re.findall(r"\w+|[^\w\s]", text or "", flags=re.UNICODE)

    def decode(self, tokens: List[str]) -> str:
        parts: List[str] = []
        for token in tokens:
            if not parts:
                parts.append(token)
                continue
            if re.fullmatch(r"[^\w\s]", token):
                parts[-1] = f"{parts[-1]}{token}"
                continue
            parts.append(token)
        return " ".join(parts)


_token_tracker = _TokenUsageTracker()
_token_usage_ctx: ContextVar[TokenUsageSummary | None] = ContextVar(
    "token_usage_summary",
    default=None,
)


def bind_token_usage(request_id: Optional[str]) -> Token:
    return _token_usage_ctx.set(TokenUsageSummary(request_id=request_id))


def reset_token_usage(token: Token) -> None:
    _token_usage_ctx.reset(token)


def current_token_usage() -> Optional[TokenUsageSummary]:
    return _token_usage_ctx.get()


def token_usage_snapshot() -> Dict[str, Any]:
    summary = current_token_usage()
    return summary.to_dict() if summary else {}


def estimate_token_count(text: str, model_name: Optional[str] = None) -> int:
    return token_count(text, model_name=model_name)


def token_count(text: str, model_name: Optional[str] = None) -> int:
    return _token_tracker.count_text(text or "", model_name=model_name)


def message_token_count(
    messages: List[Dict[str, Any]],
    model_name: Optional[str] = None,
) -> int:
    return _token_tracker.count_messages(messages or [], model_name=model_name)


def truncate_if_needed(
    text: str,
    max_tokens: int,
    model_name: Optional[str] = None,
) -> str:
    normalized_text = str(text or "")
    token_limit = max(0, int(max_tokens or 0))
    if not normalized_text or token_limit <= 0:
        return ""

    encoding = _token_tracker.encoding_for(model_name)
    encoded = encoding.encode(normalized_text)
    if len(encoded) <= token_limit:
        return normalized_text

    truncated_tokens = encoded[:token_limit]
    return _token_tracker.decode_tokens(truncated_tokens, model_name=model_name)


def truncate_messages_if_needed(
    messages: List[Dict[str, Any]],
    max_tokens: int,
    model_name: Optional[str] = None,
) -> List[Dict[str, Any]]:
    token_limit = max(0, int(max_tokens or 0))
    cloned_messages = [_clone_message(message) for message in messages or []]
    if not cloned_messages or token_limit <= 0:
        return []
    if message_token_count(cloned_messages, model_name=model_name) <= token_limit:
        return cloned_messages

    leading_system: List[Dict[str, Any]] = []
    remainder = list(cloned_messages)
    while remainder and str(remainder[0].get("role") or "").lower() == "system":
        leading_system.append(remainder.pop(0))

    selected: List[Dict[str, Any]] = []
    consumed = message_token_count(leading_system, model_name=model_name)
    if consumed > token_limit:
        collapsed_system = _collapse_message_content(leading_system)
        truncated_system = _truncate_message_content(
            {"role": "system", "content": collapsed_system},
            token_limit,
            model_name=model_name,
        )
        return [truncated_system] if truncated_system is not None else []

    for message in reversed(remainder):
        message_tokens = message_token_count([message], model_name=model_name)
        if consumed + message_tokens <= token_limit:
            selected.append(message)
            consumed += message_tokens
            continue

        remaining_tokens = token_limit - consumed
        if remaining_tokens <= 0:
            continue

        truncated_message = _truncate_message_content(
            message,
            remaining_tokens,
            model_name=model_name,
        )
        if truncated_message is not None:
            selected.append(truncated_message)
            consumed = token_limit
            break

    selected.reverse()
    return leading_system + selected


def llm_request_token_budget(model_name: Optional[str] = None) -> int:
    settings = get_settings()
    max_input_tokens = _coerce_positive_int(
        getattr(settings, "llm_max_input_tokens", None)
        or _llm_config_value("max_input_tokens")
        or 0,
    )
    reserved_output_tokens = _coerce_positive_int(
        getattr(settings, "llm_reserved_output_tokens", None)
        or _llm_config_value("reserved_output_tokens")
        or 0,
    )
    if max_input_tokens <= 0:
        return 0
    if reserved_output_tokens >= max_input_tokens:
        return max_input_tokens
    return max_input_tokens - reserved_output_tokens


def record_llm_token_usage(
    *,
    operation: str,
    model_name: Optional[str],
    prompt: Optional[str] = None,
    messages: Optional[List[Dict[str, Any]]] = None,
    completion: str = "",
    estimated: bool = True,
) -> Dict[str, Any]:
    settings = get_settings()
    if not settings.token_tracking_enabled:
        return {}

    resolved_model = model_name or settings.openai_model or "configured-llm"
    prompt_tokens = (
        _token_tracker.count_messages(messages, model_name=resolved_model)
        if messages is not None
        else _token_tracker.count_text(prompt or "", model_name=resolved_model)
    )
    completion_tokens = _token_tracker.count_text(
        completion or "",
        model_name=resolved_model,
    )
    event = TokenUsageEvent(
        operation=operation,
        model_name=resolved_model,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
        estimated=estimated,
    )

    summary = current_token_usage()
    if summary is not None:
        summary.add(event)

    payload = event.to_dict()
    logger.info("token_usage_recorded", extra=payload)
    return payload


def _llm_config_value(key: str) -> Any:
    settings = get_settings()
    llm_cfg = settings.config.get("llm", {}) if isinstance(settings.config, dict) else {}
    if not isinstance(llm_cfg, dict):
        return None
    return llm_cfg.get(key)


def _token_model_candidates(model_name: Optional[str]) -> List[str]:
    settings = get_settings()
    candidates = [
        model_name,
        getattr(settings, "token_count_model_name", None),
        _llm_config_value("token_count_model"),
        settings.openai_model,
    ]
    ordered: List[str] = []
    for candidate in candidates:
        normalized = str(candidate or "").strip()
        if normalized and normalized not in ordered:
            ordered.append(normalized)
    return ordered


def _clone_message(message: Dict[str, Any]) -> Dict[str, Any]:
    return dict(message or {})


def _truncate_message_content(
    message: Dict[str, Any],
    remaining_tokens: int,
    *,
    model_name: Optional[str] = None,
) -> Dict[str, Any] | None:
    content = message.get("content")
    if content is None:
        return None

    shell_message = _clone_message(message)
    shell_message["content"] = ""
    shell_tokens = message_token_count([shell_message], model_name=model_name)
    content_budget = remaining_tokens - shell_tokens
    if content_budget <= 0:
        return None

    truncated_message = _clone_message(message)
    truncated_message["content"] = truncate_if_needed(
        str(content),
        max_tokens=content_budget,
        model_name=model_name,
    )
    if not truncated_message["content"]:
        return None
    return truncated_message


def _collapse_message_content(messages: List[Dict[str, Any]]) -> str:
    return "\n\n".join(
        str(message.get("content") or "").strip()
        for message in messages
        if str(message.get("content") or "").strip()
    )


def _coerce_positive_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return 0
