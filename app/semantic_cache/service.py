from __future__ import annotations

import hashlib
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
from uuid import uuid4

from app.core.semantic_similarity import cosine_similarity, normalize_embedding
from app.core.settings import get_settings
from app.metrics.providers import MetricsProvider, NoOpMetricsProvider
from app.semantic_cache.providers import CacheProvider
from app.semantic_cache.vector_index import build_semantic_vector_index

logger = logging.getLogger(__name__)


def _query_preview(text: str, *, limit: int = 120) -> str:
    normalized = " ".join(str(text or "").split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit].rstrip()}... ({len(normalized)} chars)"


@dataclass
class SemanticCacheLookup:
    hit: bool
    entry: dict[str, Any] | None = None
    similarity_score: float = 0.0
    validation_score: float = 0.0
    lookup_latency_ms: float = 0.0
    latency_improvement_ms: float = 0.0
    tokens_saved: float = 0.0
    reason: str | None = None
    debug: dict[str, Any] | None = None


class SemanticCacheService:
    """
    Enterprise-grade semantic cache service with:
    - Structured logging on every hit, miss, skip, and store event
    - Per-query-type similarity thresholds (high-specificity vs. general)
    - Scope isolation to prevent cross-query cache bleed (e.g. optional vs mandatory holidays)
    - Fine-tuned similarity/validation thresholds
    """

    # Queries that enumerate specific structured data must use much stricter thresholds
    # to prevent wrong cache hits (e.g., "optional holidays" vs "mandatory holidays" ~0.87 similarity)
    _HIGH_SPECIFICITY_PATTERNS: tuple = (
        re.compile(r"\b(all|every|full list|complete list|how many)\b", re.IGNORECASE),
        re.compile(
            r"\b(optional holidays?|mandatory holidays?|public holidays?|gazetted holidays?)\b",
            re.IGNORECASE,
        ),
        re.compile(r"\b(leave balance|leave history|payroll|salary|payslip)\b", re.IGNORECASE),
        re.compile(r"\b(attendance|ticket|asset|vpn|access)\b", re.IGNORECASE),
        re.compile(r"\b(list|enumerate|show all|give me all|tell me all)\b", re.IGNORECASE),
    )

    # High-specificity queries need near-exact match to prevent factually wrong cache hits
    _HIGH_SPECIFICITY_SIMILARITY_THRESHOLD: float = 0.92
    _HIGH_SPECIFICITY_VALIDATION_THRESHOLD: float = 0.92

    def __init__(
        self,
        *,
        provider: CacheProvider,
        embeddings,
        metrics_provider: MetricsProvider | None = None,
    ) -> None:
        self._provider = provider
        self._embeddings = embeddings
        self._metrics = metrics_provider or NoOpMetricsProvider()
        self._settings = get_settings()
        self._lookup_count = 0
        self._hit_count = 0
        self._scope_entries: dict[str, dict[str, dict[str, Any]]] = {}
        self._scope_loaded_at: dict[str, datetime] = {}
        self._vector_index = build_semantic_vector_index(
            provider_name=self._index_provider(),
            hnsw_m=self._index_hnsw_m(),
            ef_search=self._index_ef_search(),
        )
        logger.info(
            "semantic_cache_service_initialized",
            extra={
                "index_provider": self._index_provider(),
                "similarity_threshold": self._similarity_threshold(),
                "validation_threshold": self._validation_threshold(),
                "high_specificity_similarity_threshold": self._HIGH_SPECIFICITY_SIMILARITY_THRESHOLD,
                "high_specificity_validation_threshold": self._HIGH_SPECIFICITY_VALIDATION_THRESHOLD,
                "ttl_seconds": self._ttl_seconds(),
                "shortlist_limit": self._shortlist_limit(),
            },
        )

    # ------------------------------------------------------------------
    # Query classification
    # ------------------------------------------------------------------

    def _is_high_specificity_query(self, query: str) -> bool:
        """
        Detect queries that enumerate specific structured data.
        These must NOT share cache with semantically-similar-but-different queries.
        Example: 'list all optional holidays' vs 'list all mandatory holidays'
        are ~0.87 cosine similar but factually incompatible.
        """
        text = (query or "").strip()
        return any(pattern.search(text) for pattern in self._HIGH_SPECIFICITY_PATTERNS)

    def _effective_thresholds(self, query: str) -> tuple[float, float]:
        """Return (similarity_threshold, validation_threshold) tuned to the query type."""
        if self._is_high_specificity_query(query):
            sim = max(self._similarity_threshold(), self._HIGH_SPECIFICITY_SIMILARITY_THRESHOLD)
            val = max(self._validation_threshold(), self._HIGH_SPECIFICITY_VALIDATION_THRESHOLD)
            return sim, val
        return self._similarity_threshold(), self._validation_threshold()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def skip_reason_for(
        self,
        *,
        query: str,
        cache_class: str | None,
        cacheable: bool,
        bypass_reason: str | None = None,
    ) -> str | None:
        if not cacheable:
            return bypass_reason or "cache_decision_non_cacheable"

        rules = self._cacheable_query_rules()
        normalized_cache_class = str(cache_class or "").strip().lower()
        blocked_classes = {
            str(item).strip().lower()
            for item in rules.get("blocked_cache_classes", [])
            if str(item).strip()
        }
        allowed_classes = {
            str(item).strip().lower()
            for item in rules.get("allow_cache_classes", [])
            if str(item).strip()
        }

        if normalized_cache_class in blocked_classes:
            return bypass_reason or "blocked_cache_class"
        if allowed_classes and normalized_cache_class not in allowed_classes:
            return bypass_reason or "cache_class_not_allowed"

        normalized_query = str(query or "").strip().lower()
        for pattern in rules.get("block_patterns", []) or []:
            try:
                if re.search(str(pattern), normalized_query, re.IGNORECASE):
                    return "query_rule_blocked"
            except re.error:
                logger.warning(
                    "semantic_cache_invalid_block_pattern", extra={"pattern": pattern}
                )
        return None

    def record_skip(self, *, reason: str, cache_class: str | None = None) -> None:
        self._metrics.increment(
            "semantic_cache_events_total",
            tags={
                "event": "skip",
                "reason": reason,
                "cache_class": str(cache_class or "unknown"),
            },
        )

    async def lookup(
        self,
        *,
        query: str,
        scope: str,
        context_signature: Optional[str] = None,
    ) -> SemanticCacheLookup:
        started_at = time.perf_counter()
        scope_ref = self._scope_ref(scope=scope, context_signature=context_signature)
        is_high_specificity = self._is_high_specificity_query(query)
        similarity_threshold, validation_threshold = self._effective_thresholds(query)

        logger.info(
            "semantic_cache_lookup_started",
            extra={
                "scope": scope,
                "scope_ref": scope_ref,
                "query_preview": _query_preview(query),
                "is_high_specificity": is_high_specificity,
                "similarity_threshold": similarity_threshold,
                "validation_threshold": validation_threshold,
            },
        )

        query_embedding = await self._embed_query(query)
        if not query_embedding:
            logger.warning(
                "semantic_cache_lookup_embed_failed",
                extra={"scope": scope, "query_preview": _query_preview(query)},
            )
            return self._miss(
                started_at=started_at,
                query=query,
                scope=scope,
                reason="embedding_failed",
                debug={
                    "candidate_count": 0,
                    "match": False,
                    "index_provider": self._vector_index.provider_name(),
                    "scope_refreshed": False,
                },
            )

        refreshed = await self._ensure_scope_loaded(scope_ref)
        entries = self._prune_expired_entries(scope_ref)
        if not entries:
            logger.info(
                "semantic_cache_lookup_miss",
                extra={
                    "scope": scope,
                    "reason": "no_candidates_in_scope",
                    "scope_refreshed": refreshed,
                    "query_preview": _query_preview(query),
                },
            )
            return self._miss(
                started_at=started_at,
                query=query,
                scope=scope,
                reason="no_candidates_in_scope",
                debug={
                    "candidate_count": 0,
                    "match": False,
                    "index_provider": self._vector_index.provider_name(),
                    "scope_refreshed": refreshed,
                },
            )

        shortlist_limit = max(1, self._shortlist_limit())
        search_result = self._vector_index.query(
            scope=scope_ref,
            embedding=query_embedding,
            limit=shortlist_limit,
        )

        best_entry: dict[str, Any] | None = None
        best_similarity = 0.0
        best_validation = 0.0
        best_tokens_saved = 0.0
        evaluated_count = 0
        candidate_scores: list[dict[str, Any]] = []

        for candidate in search_result.candidates:
            entry = entries.get(candidate.entry_id)
            if not entry:
                continue

            similarity = float(
                cosine_similarity(
                    query_embedding,
                    [float(value) for value in entry.get("embedding", [])],
                    logger_instance=logger,
                    log_context={"scope": scope_ref},
                ).score
            )
            validation = similarity
            if context_signature and entry.get("context_signature") == context_signature:
                validation = min(1.0, validation + self._context_bonus())

            evaluated_count += 1
            candidate_scores.append({
                "entry_id": candidate.entry_id,
                "cached_query": _query_preview(str(entry.get("query", "")), limit=80),
                "similarity": round(similarity, 4),
                "validation": round(validation, 4),
                "passes_threshold": (
                    similarity >= similarity_threshold
                    and validation >= validation_threshold
                ),
            })

            if (
                validation > best_validation
                or (validation == best_validation and similarity > best_similarity)
            ):
                best_entry = entry
                best_similarity = similarity
                best_validation = validation
                best_tokens_saved = self._token_savings(entry)

        debug = {
            "candidate_count": evaluated_count,
            "match": False,
            "index_provider": search_result.provider,
            "index_latency_ms": round(search_result.latency_ms, 4),
            "shortlist_size": len(search_result.candidates),
            "scope_refreshed": refreshed,
            "is_high_specificity": is_high_specificity,
            "similarity_threshold": similarity_threshold,
            "validation_threshold": validation_threshold,
            "top_candidates": candidate_scores[:5],
        }

        if best_entry is None:
            logger.info(
                "semantic_cache_lookup_miss",
                extra={
                    "scope": scope,
                    "reason": "no_semantic_match",
                    "candidate_count": evaluated_count,
                    "query_preview": _query_preview(query),
                },
            )
            return self._miss(
                started_at=started_at,
                query=query,
                scope=scope,
                reason="no_semantic_match",
                similarity_score=0.0,
                validation_score=0.0,
                debug=debug,
            )

        if best_similarity < similarity_threshold:
            logger.info(
                "semantic_cache_lookup_miss",
                extra={
                    "scope": scope,
                    "reason": "similarity_below_threshold",
                    "best_similarity": round(best_similarity, 4),
                    "similarity_threshold": similarity_threshold,
                    "is_high_specificity": is_high_specificity,
                    "best_cached_query": _query_preview(str(best_entry.get("query", "")), limit=80),
                    "incoming_query": _query_preview(query),
                    "top_candidates": candidate_scores[:3],
                },
            )
            return self._miss(
                started_at=started_at,
                query=query,
                scope=scope,
                reason="similarity_below_threshold",
                similarity_score=best_similarity,
                validation_score=best_validation,
                debug=debug,
            )

        if best_validation < validation_threshold:
            logger.info(
                "semantic_cache_lookup_miss",
                extra={
                    "scope": scope,
                    "reason": "validation_rejected",
                    "best_similarity": round(best_similarity, 4),
                    "best_validation": round(best_validation, 4),
                    "validation_threshold": validation_threshold,
                    "is_high_specificity": is_high_specificity,
                    "best_cached_query": _query_preview(str(best_entry.get("query", "")), limit=80),
                    "incoming_query": _query_preview(query),
                },
            )
            return self._miss(
                started_at=started_at,
                query=query,
                scope=scope,
                reason="validation_rejected",
                similarity_score=best_similarity,
                validation_score=best_validation,
                debug=debug,
            )

        debug["match"] = True
        lookup_latency_ms = (time.perf_counter() - started_at) * 1000.0
        latency_improvement_ms = max(
            0.0,
            float(best_entry.get("generation_latency_ms") or 0.0) - lookup_latency_ms,
        )

        self._record_lookup(hit=True)
        self._metrics.observe("semantic_cache_lookup_latency_ms", lookup_latency_ms)
        self._metrics.increment("semantic_cache_events_total", tags={"event": "hit"})

        # ✅ Prominent log line confirming semantic cache HIT
        logger.info(
            "semantic_cache_hit",
            extra={
                "scope": scope,
                "scope_ref": scope_ref,
                "similarity_score": round(best_similarity, 4),
                "validation_score": round(best_validation, 4),
                "similarity_threshold": similarity_threshold,
                "validation_threshold": validation_threshold,
                "is_high_specificity": is_high_specificity,
                "lookup_latency_ms": round(lookup_latency_ms, 2),
                "latency_improvement_ms": round(latency_improvement_ms, 2),
                "tokens_saved": best_tokens_saved,
                "cached_query": _query_preview(str(best_entry.get("query", ""))),
                "incoming_query": _query_preview(query),
            },
        )

        return SemanticCacheLookup(
            hit=True,
            entry=best_entry,
            similarity_score=best_similarity,
            validation_score=best_validation,
            lookup_latency_ms=lookup_latency_ms,
            latency_improvement_ms=latency_improvement_ms,
            tokens_saved=best_tokens_saved,
            reason=None,
            debug=debug,
        )

    async def store(
        self,
        *,
        query: str,
        scope: str,
        response_payload: dict[str, Any],
        generation_latency_ms: float,
        context_signature: Optional[str] = None,
    ) -> bool:
        query_embedding = await self._embed_query(query)
        if not query_embedding:
            logger.warning(
                "semantic_cache_store_embed_failed",
                extra={"scope": scope, "query_preview": _query_preview(query)},
            )
            return False

        scope_ref = self._scope_ref(scope=scope, context_signature=context_signature)
        entry_id = uuid4().hex
        now = datetime.now(timezone.utc)
        entry = {
            "entry_id": entry_id,
            "scope": scope,
            "scope_ref": scope_ref,
            "query": str(query or "").strip(),
            "context_signature": context_signature,
            "response_payload": response_payload,
            "embedding": query_embedding,
            "created_at": now.isoformat(),
            "expires_at": (now + timedelta(seconds=self._ttl_seconds())).isoformat(),
            "generation_latency_ms": float(generation_latency_ms or 0.0),
            "is_high_specificity": self._is_high_specificity_query(query),
        }

        entry_key = self._entry_key(entry_id)
        index_key = self._index_key(scope_ref)

        existing_ids = await self._provider.get_json(index_key)
        if not isinstance(existing_ids, list):
            existing_ids = []
        if entry_id not in existing_ids:
            existing_ids.append(entry_id)

        stored_entry = await self._provider.set_json(
            entry_key,
            entry,
            ttl_seconds=self._ttl_seconds(),
        )
        stored_index = await self._provider.set_json(
            index_key,
            existing_ids,
            ttl_seconds=self._ttl_seconds(),
        )

        if not (stored_entry and stored_index):
            logger.error(
                "semantic_cache_store_failed",
                extra={"scope": scope, "entry_id": entry_id, "query_preview": _query_preview(query)},
            )
            return False

        scoped_entries = self._scope_entries.setdefault(scope_ref, {})
        scoped_entries[entry_id] = entry
        self._scope_loaded_at[scope_ref] = now
        self._vector_index.upsert(
            scope=scope_ref,
            entry_id=entry_id,
            embedding=query_embedding,
        )

        self._metrics.increment("semantic_cache_events_total", tags={"event": "store"})
        logger.info(
            "semantic_cache_entry_stored",
            extra={
                "scope": scope,
                "scope_ref": scope_ref,
                "entry_id": entry_id,
                "query_preview": _query_preview(query),
                "is_high_specificity": self._is_high_specificity_query(query),
                "ttl_seconds": self._ttl_seconds(),
                "total_entries_in_scope": len(scoped_entries),
            },
        )
        return True

    async def warm_up(self, scopes: list[str]) -> None:
        unique_scopes = [str(scope).strip() for scope in scopes if str(scope).strip()]
        if not unique_scopes:
            return
        for scope in unique_scopes:
            scope_ref = self._scope_ref(scope=scope, context_signature=None)
            try:
                await self._ensure_scope_loaded(scope_ref)
                logger.info(
                    "semantic_cache_scope_warmed",
                    extra={
                        "scope": scope,
                        "scope_ref": scope_ref,
                        "entry_count": len(self._scope_entries.get(scope_ref, {})),
                    },
                )
            except Exception as exc:
                logger.warning(
                    "semantic_cache_scope_warm_failed",
                    extra={"scope": scope, "error": str(exc)},
                    exc_info=True,
                )

    async def _ensure_scope_loaded(self, scope_ref: str) -> bool:
        if not self._should_refresh_scope(scope_ref):
            return False

        index_key = self._index_key(scope_ref)
        entry_ids = await self._provider.get_json(index_key)
        if not isinstance(entry_ids, list):
            entry_ids = []

        entry_keys = [self._entry_key(str(entry_id)) for entry_id in entry_ids]
        entry_payloads = (
            await self._provider.get_many_json(entry_keys)
            if entry_keys
            else []
        )

        valid_entries: dict[str, dict[str, Any]] = {}
        valid_ids: list[str] = []
        now = datetime.now(timezone.utc)

        for entry_id, payload in zip(entry_ids, entry_payloads):
            if not isinstance(payload, dict):
                continue
            expires_at = self._parse_datetime(payload.get("expires_at"))
            if expires_at is not None and expires_at <= now:
                continue
            valid_entries[str(entry_id)] = payload
            valid_ids.append(str(entry_id))

        if valid_ids != [str(entry_id) for entry_id in entry_ids]:
            await self._provider.set_json(
                index_key,
                valid_ids,
                ttl_seconds=self._ttl_seconds(),
            )

        self._scope_entries[scope_ref] = valid_entries
        self._scope_loaded_at[scope_ref] = now
        self._vector_index.hydrate(
            scope=scope_ref,
            embeddings_by_id={
                entry_id: payload.get("embedding", [])
                for entry_id, payload in valid_entries.items()
            },
        )
        logger.debug(
            "semantic_cache_scope_loaded",
            extra={
                "scope_ref": scope_ref,
                "valid_entry_count": len(valid_entries),
                "expired_pruned": len(entry_ids) - len(valid_ids),
            },
        )
        return True

    def _prune_expired_entries(self, scope_ref: str) -> dict[str, dict[str, Any]]:
        scoped_entries = self._scope_entries.get(scope_ref, {})
        if not scoped_entries:
            return {}

        now = datetime.now(timezone.utc)
        valid_entries = {
            entry_id: payload
            for entry_id, payload in scoped_entries.items()
            if not self._is_expired(payload, now)
        }
        if len(valid_entries) != len(scoped_entries):
            pruned_count = len(scoped_entries) - len(valid_entries)
            logger.info(
                "semantic_cache_entries_pruned",
                extra={"scope_ref": scope_ref, "pruned_count": pruned_count},
            )
            self._scope_entries[scope_ref] = valid_entries
            self._vector_index.hydrate(
                scope=scope_ref,
                embeddings_by_id={
                    entry_id: payload.get("embedding", [])
                    for entry_id, payload in valid_entries.items()
                },
            )
        return valid_entries

    async def _embed_query(self, query: str) -> list[float]:
        raw_embedding = await self._embeddings.embed_query(str(query or "").strip())
        normalized = normalize_embedding(
            raw_embedding,
            precision=self._embedding_precision(),
            logger_instance=logger,
            log_context={"component": "semantic_cache"},
        )
        return list(normalized.values)

    def _record_lookup(self, *, hit: bool) -> None:
        self._lookup_count += 1
        if hit:
            self._hit_count += 1
        hit_rate = self._hit_count / self._lookup_count if self._lookup_count else 0.0
        self._metrics.set_gauge("semantic_cache_hit_rate", hit_rate)

    def _miss(
        self,
        *,
        started_at: float,
        query: str,
        scope: str,
        reason: str,
        similarity_score: float = 0.0,
        validation_score: float = 0.0,
        debug: dict[str, Any] | None = None,
    ) -> SemanticCacheLookup:
        lookup_latency_ms = (time.perf_counter() - started_at) * 1000.0
        self._record_lookup(hit=False)
        self._metrics.observe("semantic_cache_lookup_latency_ms", lookup_latency_ms)
        self._metrics.increment(
            "semantic_cache_events_total",
            tags={"event": "miss", "reason": reason},
        )
        return SemanticCacheLookup(
            hit=False,
            entry=None,
            similarity_score=similarity_score,
            validation_score=validation_score,
            lookup_latency_ms=lookup_latency_ms,
            latency_improvement_ms=0.0,
            tokens_saved=0.0,
            reason=reason,
            debug=debug,
        )

    def _should_refresh_scope(self, scope_ref: str) -> bool:
        loaded_at = self._scope_loaded_at.get(scope_ref)
        if loaded_at is None:
            return True
        age_seconds = (datetime.now(timezone.utc) - loaded_at).total_seconds()
        return age_seconds >= self._index_refresh_interval_seconds()

    def _token_savings(self, entry: dict[str, Any]) -> float:
        response_payload = entry.get("response_payload") or {}
        token_usage = response_payload.get("token_usage") or {}
        try:
            saved = float(token_usage.get("tokens_saved") or 0.0)
        except (TypeError, ValueError):
            saved = 0.0
        try:
            total = float(token_usage.get("total_tokens") or 0.0)
        except (TypeError, ValueError):
            total = 0.0
        return max(saved, total)

    def _scope_ref(self, *, scope: str, context_signature: Optional[str]) -> str:
        normalized_scope = str(scope or "global").strip()
        if not context_signature:
            return normalized_scope
        digest = hashlib.sha256(str(context_signature).encode("utf-8")).hexdigest()[:16]
        return f"{normalized_scope}:{digest}"

    def _index_key(self, scope_ref: str) -> str:
        return f"cache:semantic:index:{scope_ref}"

    def _entry_key(self, entry_id: str) -> str:
        return f"cache:semantic:entry:{entry_id}"

    def _parse_datetime(self, value: Any) -> datetime | None:
        if not value:
            return None
        try:
            return datetime.fromisoformat(str(value))
        except (TypeError, ValueError):
            return None

    def _is_expired(self, payload: dict[str, Any], now: datetime) -> bool:
        expires_at = self._parse_datetime(payload.get("expires_at"))
        return expires_at is not None and expires_at <= now

    def _config(self) -> dict[str, Any]:
        config = self._settings.config.get("semantic_cache", {})
        return config if isinstance(config, dict) else {}

    def _cacheable_query_rules(self) -> dict[str, Any]:
        rules = self._config().get("cacheable_query_rules", {})
        return rules if isinstance(rules, dict) else {}

    def _ttl_seconds(self) -> int:
        return int(
            self._config().get(
                "ttl_seconds",
                getattr(self._settings, "semantic_cache_ttl_seconds", 1800),
            )
        )

    def _similarity_threshold(self) -> float:
        return float(
            self._config().get(
                "similarity_threshold",
                getattr(self._settings, "semantic_cache_similarity_threshold", 0.82),
            )
        )

    def _validation_threshold(self) -> float:
        return float(
            self._config().get(
                "validation_threshold",
                getattr(self._settings, "semantic_cache_validation_threshold", 0.85),
            )
        )

    def _embedding_precision(self) -> int:
        return int(
            self._config().get(
                "embedding_precision",
                getattr(self._settings, "semantic_cache_embedding_precision", 6),
            )
        )

    def _context_bonus(self) -> float:
        return float(
            self._config().get(
                "context_bonus",
                getattr(self._settings, "semantic_cache_context_bonus", 0.05),
            )
        )

    def _shortlist_limit(self) -> int:
        return int(
            self._config().get(
                "shortlist_limit",
                getattr(self._settings, "semantic_cache_shortlist_limit", 24),
            )
        )

    def _index_provider(self) -> str:
        config = self._config()
        index_config = config.get("index", {}) if isinstance(config.get("index"), dict) else {}
        return str(
            getattr(self._settings, "semantic_cache_index_provider", None)
            or index_config.get("provider")
            or "brute_force"
        ).strip().lower()

    def _index_hnsw_m(self) -> int:
        config = self._config()
        index_config = config.get("index", {}) if isinstance(config.get("index"), dict) else {}
        return int(
            index_config.get(
                "hnsw_m",
                getattr(self._settings, "semantic_cache_index_hnsw_m", 32),
            )
        )

    def _index_ef_search(self) -> int:
        config = self._config()
        index_config = config.get("index", {}) if isinstance(config.get("index"), dict) else {}
        return int(
            index_config.get(
                "ef_search",
                getattr(self._settings, "semantic_cache_index_ef_search", 64),
            )
        )

    def _index_refresh_interval_seconds(self) -> int:
        config = self._config()
        index_config = config.get("index", {}) if isinstance(config.get("index"), dict) else {}
        return int(
            index_config.get(
                "refresh_interval_seconds",
                getattr(self._settings, "semantic_cache_index_refresh_interval_seconds", 15),
            )
        )
