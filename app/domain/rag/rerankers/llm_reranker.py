from __future__ import annotations

import asyncio
import json
import logging
from typing import List

from app.domain.rag.models import RetrievedDocument
from app.domain.rag.reranker import Reranker
from app.infrastructure.llm.base import BaseLLM

logger = logging.getLogger(__name__)


class LLMReranker(Reranker):
    def __init__(self, llm: BaseLLM | None) -> None:
        self._llm = llm

    async def rerank(
        self,
        query: str,
        docs: List[RetrievedDocument],
        top_k: int = 8,
    ) -> List[RetrievedDocument]:
        if not docs:
            return []
        if self._llm is None:
            return docs[:top_k]

        candidates = docs[:10]
        scores = await asyncio.gather(
            *(self._score_one(query=query, doc=doc) for doc in candidates),
            return_exceptions=True,
        )

        rescored: List[RetrievedDocument] = []
        for doc, score_result in zip(candidates, scores):
            metadata = dict(doc.metadata or {})
            if isinstance(score_result, Exception):
                score = float(metadata.get("fusion_score", doc.score))
            else:
                score = score_result
            metadata["rerank_score"] = score
            rescored.append(
                RetrievedDocument(
                    id=doc.id,
                    score=score,
                    text=doc.text,
                    metadata=metadata,
                )
            )

        rescored.sort(key=lambda item: item.score, reverse=True)
        tail = docs[10:]
        combined = rescored + tail
        return combined[:top_k]

    async def _score_one(self, query: str, doc: RetrievedDocument) -> float:
        response = await self._llm.generate(  # type: ignore[union-attr]
            prompt=(
                "On a scale of 0.0 to 1.0, how relevant is this passage to the query?\n"
                f"Query: {query}\n"
                f"Passage: {(doc.text or '')[:600]}\n"
                'Return ONLY a JSON: {"score": 0.85}'
            ),
            response_format={"type": "json_object"},
        )
        payload = json.loads(response)
        raw_score = payload.get("score")
        score = float(raw_score)
        return max(0.0, min(1.0, score))
