from __future__ import annotations

import hashlib
from typing import Any


def _stable_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def build_cache_key(namespace: str, identifier: str, **parts: Any) -> str:
    """
    Generic namespaced cache key builder.

    Example:
        build_cache_key("tool", "leave_balance", employee="EMP123", month="2025-03")
        -> tool:leave_balance:employee=EMP123:month=2025-03
    """
    base = f"{namespace}:{identifier}"

    if not parts:
        return base

    normalized_parts = []
    for key in sorted(parts.keys()):
        value = parts[key]
        if value is None:
            continue
        normalized_parts.append(f"{key}={value}")

    if not normalized_parts:
        return base

    return f"{base}:" + ":".join(normalized_parts)


def rag_key(query: str, user_scope: str | None = None) -> str:
    scope = user_scope or "global"
    normalized = query.strip().lower()
    return f"rag:{scope}:{_stable_hash(normalized)}"


def embedding_key(text: str, model_name: str) -> str:
    normalized = text.strip()
    return f"embed:{model_name}:{_stable_hash(normalized)}"


def tool_key(tool_name: str, identifier: str, extra: str | None = None) -> str:
    suffix = f":{_stable_hash(extra)}" if extra else ""
    return f"tool:{tool_name}:{identifier}{suffix}"


def auth_key(name: str) -> str:
    return f"auth:{name}"


def rate_limit_key(scope: str, identifier: str) -> str:
    return f"rate:{scope}:{identifier}"


def session_summary_key(session_id: str) -> str:
    return f"session:{session_id}:summary"
