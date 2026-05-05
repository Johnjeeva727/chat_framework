from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List

from app.domain.rag.models import RetrievedDocument

logger = logging.getLogger(__name__)


class HybridFusion:
    """
    Combines dense and lexical ranked lists using reciprocal-rank fusion.
    """

    def __init__(
        self,
        rrf_k: int = 60,
        dense_weight: float = 0.7,
        keyword_weight: float = 0.3,
    ) -> None:
        self._rrf_k = max(1, rrf_k)
        self._dense_weight = float(dense_weight)
        self._keyword_weight = float(keyword_weight)

    def fuse(
        self,
        ranked_lists: List[List[RetrievedDocument]],
        *,
        dense_list_count: int = 0,
    ) -> List[RetrievedDocument]:
        logger.info("[HybridFusion] Ranked lists=%s", len(ranked_lists))

        scores: Dict[str, float] = defaultdict(float)
        best_docs: Dict[str, RetrievedDocument] = {}

        dense_weight_each = (
            self._dense_weight / max(dense_list_count, 1)
            if dense_list_count > 0
            else self._dense_weight
        )
        for index, result_list in enumerate(ranked_lists):
            list_weight = dense_weight_each if index < dense_list_count else self._keyword_weight
            for rank, doc in enumerate(result_list, start=1):
                scores[doc.id] += list_weight * (1.0 / (self._rrf_k + rank))

                existing = best_docs.get(doc.id)
                if existing is None or doc.score > existing.score:
                    best_docs[doc.id] = doc

        fused: List[RetrievedDocument] = []
        for doc_id, doc in best_docs.items():
            metadata = dict(doc.metadata or {})
            metadata["fusion_score"] = scores[doc_id]

            fused.append(
                RetrievedDocument(
                    id=doc.id,
                    score=scores[doc_id],
                    text=doc.text,
                    metadata=metadata,
                )
            )

        fused.sort(key=lambda d: d.score, reverse=True)

        logger.info("[HybridFusion] Fused docs=%s", len(fused))
        return fused
