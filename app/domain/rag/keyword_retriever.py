from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Set

from app.domain.rag.models import RetrievedDocument
from app.infrastructure.vector_store.base import BaseVectorStore

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = {
    "a", "an", "and", "are", "can", "could", "for", "from", "how", "i", "in",
    "is", "me", "my", "of", "on", "please", "show", "tell", "the", "to",
    "what", "when", "where", "which", "who", "why", "with", "you", "your",
}


class KeywordRetriever:
    """
    Step 7 lexical retriever.

    Works over already indexed chunks in the vector store.
    No hardcoded content.
    """

    def __init__(
        self,
        store: BaseVectorStore,
        fetch_limit: int = 300,
        min_token_length: int = 2,
    ) -> None:
        self._store = store
        self._fetch_limit = fetch_limit
        self._min_token_length = min_token_length

    async def retrieve(
        self,
        query: str,
        k: int = 8,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[RetrievedDocument]:
        if not query.strip():
            return []

        logger.info(
            "[KeywordRetriever] Query=%s filters=%s fetch_limit=%s",
            query,
            filters,
            self._fetch_limit,
        )

        candidates = await self._store.fetch_all(
            filters=filters,
            limit=max(k * 20, self._fetch_limit),
        )

        logger.info("[KeywordRetriever] Candidates fetched=%s", len(candidates))

        if not candidates:
            logger.info("[KeywordRetriever] No candidates available")
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            logger.info("[KeywordRetriever] No usable query tokens")
            return []

        scored: List[RetrievedDocument] = []
        query_phrase = query.strip().casefold()

        for item in candidates:
            metadata = item.metadata or {}
            text = (
                metadata.get("text")
                or metadata.get("content")
                or metadata.get("chunk_text")
                or ""
            )
            if not text.strip():
                continue

            doc_tokens = self._tokenize(text)
            if not doc_tokens:
                continue

            score = self._score(
                query_phrase=query_phrase,
                query_tokens=query_tokens,
                text=text,
                metadata=metadata,
                doc_tokens=doc_tokens,
            )
            if score <= 0:
                continue

            scored.append(
                RetrievedDocument(
                    id=item.id,
                    score=score,
                    text=text,
                    metadata=metadata,
                )
            )

        scored.sort(key=lambda d: d.score, reverse=True)

        logger.info("[KeywordRetriever] Matched docs=%s", len(scored))
        return scored[:k]

    def _score(
        self,
        query_phrase: str,
        query_tokens: List[str],
        text: str,
        metadata: Dict[str, Any],
        doc_tokens: List[str],
    ) -> float:
        text_lower = text.casefold()
        token_counts = Counter(doc_tokens)
        unique_doc_tokens: Set[str] = set(doc_tokens)

        overlap = sum(1 for token in query_tokens if token in unique_doc_tokens)
        coverage = overlap / max(len(set(query_tokens)), 1)

        tf_score = 0.0
        for token in query_tokens:
            tf_score += math.log(1 + token_counts.get(token, 0))

        phrase_bonus = 1.0 if query_phrase and query_phrase in text_lower else 0.0

        metadata_bonus = 0.0
        for field in ("policy_type", "country", "region", "department", "document_key", "section_title", "file_name"):
            value = metadata.get(field)
            if isinstance(value, str):
                value_cf = value.casefold()
                if value_cf and value_cf in query_phrase:
                    metadata_bonus += 0.35

        latest_bonus = 0.15 if metadata.get("is_latest") is True else 0.0

        return (
            1.8 * coverage
            + 0.9 * tf_score
            + 1.2 * phrase_bonus
            + metadata_bonus
            + latest_bonus
        )

    def _tokenize(self, text: str) -> List[str]:
        tokens = [t.casefold() for t in _TOKEN_PATTERN.findall(text or "")]
        return [
            t for t in tokens
            if len(t) >= self._min_token_length and t not in _STOPWORDS
        ]
