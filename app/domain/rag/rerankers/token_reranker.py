from __future__ import annotations

import logging
import re
from typing import List, Set

from app.domain.rag.models import RetrievedDocument
from app.domain.rag.reranker import Reranker

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "could",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "me",
    "my",
    "of",
    "on",
    "please",
    "show",
    "tell",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "you",
    "your",
}


class TokenReranker(Reranker):
    async def rerank(
        self,
        query: str,
        docs: List[RetrievedDocument],
        top_k: int = 8,
    ) -> List[RetrievedDocument]:
        if not docs:
            logger.info("[TokenReranker] No docs received for query=%s", query)
            return []

        query_cf = query.casefold()
        query_tokens = self._tokenize(query)

        rescored: List[RetrievedDocument] = []
        for doc in docs:
            score = self._score_doc(
                query_cf=query_cf,
                query_tokens=query_tokens,
                doc=doc,
            )
            metadata = dict(doc.metadata or {})
            metadata["rerank_score"] = score

            rescored.append(
                RetrievedDocument(
                    id=doc.id,
                    score=score,
                    text=doc.text,
                    metadata=metadata,
                )
            )

        rescored.sort(key=lambda d: d.score, reverse=True)
        return rescored[:top_k]

    def _score_doc(
        self,
        query_cf: str,
        query_tokens: Set[str],
        doc: RetrievedDocument,
    ) -> float:
        metadata = doc.metadata or {}
        text = (doc.text or "").casefold()
        text_tokens = self._tokenize(text)

        overlap = len(query_tokens.intersection(text_tokens))
        overlap_ratio = overlap / max(len(query_tokens), 1)

        phrase_hit = 1.0 if query_cf and query_cf in text else 0.0

        metadata_hit = 0.0
        for field in ("policy_type", "country", "region", "department", "section_title", "document_key", "file_name"):
            value = metadata.get(field)
            if isinstance(value, str) and value.casefold() in query_cf:
                metadata_hit += 0.30

        dense_or_fusion = float(metadata.get("fusion_score", doc.score))
        latest_bonus = 0.20 if metadata.get("is_latest") is True else 0.0

        return (
            1.50 * dense_or_fusion
            + 1.20 * overlap_ratio
            + 0.80 * phrase_hit
            + metadata_hit
            + latest_bonus
        )

    def _tokenize(self, text: str) -> Set[str]:
        return {
            t.casefold()
            for t in _TOKEN_PATTERN.findall(text or "")
            if t.casefold() not in _STOPWORDS
        }
