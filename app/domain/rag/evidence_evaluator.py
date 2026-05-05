from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

from app.domain.rag.models import RetrievedDocument

logger = logging.getLogger(__name__)


@dataclass
class EvidenceDecision:
    selected_docs: List[RetrievedDocument]
    average_score: float
    max_score: float
    is_sufficient: bool
    reason: str


class EvidenceEvaluator:
    """
    Step 8:
    Evaluates whether retrieved evidence is strong enough
    to produce a grounded answer.
    """

    def __init__(
        self,
        min_docs: int = 1,
        min_average_score: float = 0.20,
        min_max_score: float = 0.30,
    ) -> None:
        self._min_docs = min_docs
        self._min_average_score = min_average_score
        self._min_max_score = min_max_score

    def evaluate(
        self,
        docs: List[RetrievedDocument],
    ) -> EvidenceDecision:
        if not docs:
            logger.info("[EvidenceEvaluator] No docs available")
            return EvidenceDecision(
                selected_docs=[],
                average_score=0.0,
                max_score=0.0,
                is_sufficient=False,
                reason="no_retrieved_documents",
            )

        scores = [float(doc.score) for doc in docs]
        avg_score = sum(scores) / len(scores)
        max_score = max(scores)

        # Require at least one doc with a fusion score or strong retrieval metadata
        has_strong_signal = any(
            (
                float((doc.metadata or {}).get("fusion_score", 0.0)) > 0.0
                or float((doc.metadata or {}).get("rerank_score", 0.0)) >= self._min_max_score
            )
            for doc in docs
        )

        is_sufficient = (
            len(docs) >= self._min_docs
            and avg_score >= self._min_average_score
            and max_score >= self._min_max_score
            and has_strong_signal
        )

        reason = "sufficient_evidence" if is_sufficient else "weak_evidence"

        logger.info(
            "[EvidenceEvaluator] docs=%s avg=%.4f max=%.4f strong_signal=%s sufficient=%s reason=%s",
            len(docs),
            avg_score,
            max_score,
            has_strong_signal,
            is_sufficient,
            reason,
        )

        return EvidenceDecision(
            selected_docs=docs,
            average_score=avg_score,
            max_score=max_score,
            is_sufficient=is_sufficient,
            reason=reason,
        )
