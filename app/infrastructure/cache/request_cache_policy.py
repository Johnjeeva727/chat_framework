from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from enum import StrEnum

logger = logging.getLogger(__name__)


class CacheClass(StrEnum):
    USER = "user"
    ORG = "org"
    GLOBAL = "global"
    NON_CACHEABLE = "non-cacheable"

_LEADING_FILLER_PATTERN = re.compile(
    r"^(what is|what are|what's|show me|show|tell me|give me|explain|can you share|can you show|please share|please show)\s+",
    re.IGNORECASE,
)
_HISTORY_REFERENCE_PATTERNS = (
    re.compile(r"\b(what (did|have) i (ask|asked|said|told)|my (last|previous|earlier) (question|message|query))\b", re.IGNORECASE),
    re.compile(r"\bwhat i asked before\b", re.IGNORECASE),
    re.compile(r"\bwhat i asked (you )?(earlier|before)\b", re.IGNORECASE),
    re.compile(r"\bwhat all did i ask( you)? before\b", re.IGNORECASE),
    re.compile(r"\bwhat have i asked before\b", re.IGNORECASE),
    re.compile(r"\bwhat all have i asked\b", re.IGNORECASE),
    re.compile(r"\b(show me (my|our|the) (chat|conversation|history|messages?))\b", re.IGNORECASE),
    re.compile(r"\b(summarize (our|my|the|this) (chat|conversation|session|discussion))\b", re.IGNORECASE),
    re.compile(r"\b(what (have )?(we|i) (talked|discussed|spoken) about)\b", re.IGNORECASE),
    re.compile(r"\b(recall|remember) (what|our|my)\b", re.IGNORECASE),
    re.compile(r"\b(go back|earlier in (our|this) (conversation|chat|session))\b", re.IGNORECASE),
)

_SENSITIVE_PATTERNS = (
    re.compile(r"\b(my|mine)\b", re.IGNORECASE),
    re.compile(r"\b(password|salary|payslip|leave balance|ticket|claim|employee id|email)\b", re.IGNORECASE),
)

_BYPASS_PATTERNS = (
    re.compile(r"\b(reset password|otp|token|secret|credential)\b", re.IGNORECASE),
)

_ORG_SHARED_PATTERNS = (
    re.compile(
        r"\b(policy|guidelines?|rules?|holiday|leave|office|benefit|benefits|vpn|access process|hr policy|it policy|meal card|relocation|reimbursement|allowance)\b",
        re.IGNORECASE,
    ),
)

_GLOBAL_PATTERNS = (
    re.compile(r"\b(jwks|config|embedding|healthcheck|metadata)\b", re.IGNORECASE),
)

_CANONICAL_TOKEN_REPLACEMENTS = (
    (re.compile(r"\bguidelines?\b", re.IGNORECASE), "policy"),
    (re.compile(r"\brules?\b", re.IGNORECASE), "policy"),
    (re.compile(r"\bprocess\b", re.IGNORECASE), "policy"),
    (re.compile(r"\bmeal\s+cards?\b", re.IGNORECASE), "meal card"),
    (re.compile(r"\bwork\s+from\s+office\b", re.IGNORECASE), "office work"),
    (re.compile(r"\bwork\s+from\s+home\b", re.IGNORECASE), "remote work"),
)

_DROP_TOKENS = frozenset(
    {
        "a",
        "an",
        "for",
        "how",
        "latest",
        "of",
        "on",
        "regarding",
        "the",
        "to",
    }
)


@dataclass(frozen=True)
class CacheDecision:
    cache_class: CacheClass
    cache_key: str | None
    ttl_seconds: int
    bypass_reason: str | None = None

    @property
    def cacheable(self) -> bool:
        return self.cache_key is not None


class RequestCachePolicy:
    def __init__(
        self,
        default_ttl_seconds: int,
        tool_ttl_seconds: int,
        rag_ttl_seconds: int,
        ttl_by_class: dict[str, int] | None = None,
    ) -> None:
        self._default_ttl = default_ttl_seconds
        self._tool_ttl = tool_ttl_seconds
        self._rag_ttl = rag_ttl_seconds
        self._ttl_by_class = {
            str(key).strip().lower(): int(value)
            for key, value in (ttl_by_class or {}).items()
            if str(key).strip()
        }

    def classify(
        self,
        *,
        message: str,
        user_id: str | None,
        org_id: str | None,
        route: str = "chat",
    ) -> CacheDecision:
        normalized = (message or "").strip().lower()

        if not normalized:
            return CacheDecision(CacheClass.NON_CACHEABLE, None, 0, "empty_message")

        if any(pattern.search(normalized) for pattern in _HISTORY_REFERENCE_PATTERNS):
            return CacheDecision(CacheClass.NON_CACHEABLE, None, 0, "history_reference_bypass")

        if any(pattern.search(normalized) for pattern in _BYPASS_PATTERNS):
            return CacheDecision(CacheClass.NON_CACHEABLE, None, 0, "sensitive_bypass")

        if any(pattern.search(normalized) for pattern in _SENSITIVE_PATTERNS):
            return CacheDecision(CacheClass.NON_CACHEABLE, None, 0, "user_scoped_tool_bypass")

        if any(pattern.search(normalized) for pattern in _ORG_SHARED_PATTERNS):
            if not org_id:
                return CacheDecision(CacheClass.NON_CACHEABLE, None, 0, "missing_org_scope")
            message_hash = self._message_hash(normalized, shared_scope=True)
            # AUDIT-FIX: org-shared responses must use org-scoped cache keys, not route-prefixed ad hoc keys.
            return CacheDecision(
                CacheClass.ORG,
                f"cache:org:{org_id}:{message_hash}",
                self._ttl_for("policy"),
            )

        if any(pattern.search(normalized) for pattern in _GLOBAL_PATTERNS):
            message_hash = self._message_hash(normalized, shared_scope=True)
            return CacheDecision(
                CacheClass.GLOBAL,
                f"cache:global:{message_hash}",
                self._ttl_for("generic"),
            )

        if user_id:
            message_hash = self._message_hash(normalized, shared_scope=False)
            # AUDIT-FIX: user-private cache entries now follow the required `cache:user:{user_id}:{hash}` namespace.
            return CacheDecision(
                CacheClass.USER,
                f"cache:user:{user_id}:{message_hash}",
                self._ttl_for("personal"),
            )

        return CacheDecision(CacheClass.NON_CACHEABLE, None, 0, "classifier_default_bypass")

    def _ttl_for(self, cache_class: str) -> int:
        normalized = str(cache_class or "").strip().lower()
        return int(self._ttl_by_class.get(normalized, self._rag_ttl))

    def _message_hash(self, normalized_message: str, *, shared_scope: bool) -> str:
        cache_basis = normalized_message
        if shared_scope:
            cache_basis = self._canonicalize_shared_query(normalized_message)
        return hashlib.sha256(cache_basis.encode("utf-8")).hexdigest()

    def _canonicalize_shared_query(self, normalized_message: str) -> str:
        canonical = _LEADING_FILLER_PATTERN.sub("", normalized_message.strip())
        canonical = re.sub(r"[^a-z0-9\s]", " ", canonical)

        for pattern, replacement in _CANONICAL_TOKEN_REPLACEMENTS:
            canonical = pattern.sub(replacement, canonical)

        tokens = [
            token
            for token in canonical.split()
            if token and token not in _DROP_TOKENS
        ]
        if not tokens:
            return normalized_message

        deduped_tokens: list[str] = []
        seen_tokens: set[str] = set()
        for token in tokens:
            if token in seen_tokens:
                continue
            seen_tokens.add(token)
            deduped_tokens.append(token)

        ordered_tokens = sorted(deduped_tokens)
        return " ".join(ordered_tokens)
