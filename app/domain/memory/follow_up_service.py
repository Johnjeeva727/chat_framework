from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional

from app.core.semantic_similarity import (
    cosine_similarity,
    lexical_token_set,
    normalize_embedding_text,
)
from app.core.settings import get_settings
from app.domain.memory.context_models import FollowUpAnalysis
from app.infrastructure.embeddings.base import BaseEmbeddings

logger = logging.getLogger(__name__)

_REFERENCE_PHRASES = (
    "what about",
    "how about",
    "summarize this",
    "summarize that",
    "explain this",
    "explain that",
    "tell me more",
    "more on this",
    "more on that",
)


class FollowUpService:
    def __init__(self, embeddings: Optional[BaseEmbeddings] = None) -> None:
        self._embeddings = embeddings
        self._settings = get_settings()

    async def analyze(
        self,
        query: str,
        history: List[Dict[str, str]],
        summary: Optional[str] = None,
    ) -> FollowUpAnalysis:
        cleaned_query = str(query or "").strip()
        if not cleaned_query:
            return FollowUpAnalysis(effective_query="")

        prior_turns = self._prior_user_turns(history, current_query=cleaned_query)
        if not prior_turns:
            return FollowUpAnalysis(effective_query=cleaned_query)

        query_embedding = await self._embed_query(cleaned_query)
        query_tokens = lexical_token_set(cleaned_query)

        anchor_message = None
        best_similarity = 0.0
        best_lexical = 0.0

        for turn in prior_turns:
            candidate_message = turn["user_message"]
            candidate_embedding = await self._embed_query(candidate_message)
            similarity_score = self._similarity(query_embedding, candidate_embedding)
            lexical_score = self._lexical_overlap(
                query_tokens,
                lexical_token_set(candidate_message),
            )
            combined_score = max(similarity_score, lexical_score)

            if combined_score >= max(best_similarity, best_lexical):
                anchor_message = candidate_message
                best_similarity = similarity_score
                best_lexical = lexical_score

        if not anchor_message:
            anchor_message = prior_turns[-1]["user_message"]

        is_follow_up = self._is_follow_up(
            query=cleaned_query,
            similarity_score=best_similarity,
            lexical_score=best_lexical,
        )

        if not is_follow_up:
            return FollowUpAnalysis(
                is_follow_up=False,
                reason=None,
                similarity_score=best_similarity,
                anchor_message=anchor_message,
                effective_query=cleaned_query,
            )

        effective_query = self._merge_query(
            anchor_message=anchor_message,
            assistant_context=self._assistant_context_for(anchor_message, prior_turns),
            query=cleaned_query,
            summary=summary,
        )

        return FollowUpAnalysis(
            is_follow_up=True,
            reason=self._reason(cleaned_query, best_similarity, best_lexical),
            similarity_score=best_similarity,
            anchor_message=anchor_message,
            effective_query=effective_query,
        )

    def _prior_user_turns(
        self,
        history: List[Dict[str, str]],
        *,
        current_query: str,
    ) -> List[Dict[str, Optional[str]]]:
        turns: List[Dict[str, Optional[str]]] = []
        active_user_message: Optional[str] = None

        for item in history:
            role = str(item.get("role") or "").strip().lower()
            content = str(item.get("content") or "").strip()
            if not content:
                continue

            if role == "user":
                active_user_message = content
                turns.append({"user_message": content, "assistant_message": None})
                continue

            if role == "assistant" and turns:
                turns[-1]["assistant_message"] = content

        normalized_current = current_query.lower()
        return [
            turn
            for turn in turns
            if str(turn.get("user_message") or "").strip().lower() != normalized_current
        ]

    async def _embed_query(self, text: str) -> List[float]:
        if self._embeddings is None:
            return []
        try:
            return await self._embeddings.embed_query(normalize_embedding_text(text))
        except Exception:
            logger.warning("follow_up_embedding_failed", extra={"query": text[:120]})
            return []

    def _similarity(self, left: List[float], right: List[float]) -> float:
        if not left or not right:
            return 0.0
        return cosine_similarity(
            left,
            right,
            logger_instance=logger,
            log_context={},
        ).score

    def _lexical_overlap(self, left_tokens: set[str], right_tokens: set[str]) -> float:
        if not left_tokens or not right_tokens:
            return 0.0
        overlap = len(left_tokens & right_tokens)
        baseline = max(1, min(len(left_tokens), len(right_tokens)))
        return overlap / baseline

    def _is_follow_up(
        self,
        *,
        query: str,
        similarity_score: float,
        lexical_score: float,
    ) -> bool:
        lowered = query.strip().lower()
        query_tokens = re.findall(r"[a-z0-9]+", lowered)

        reference_terms = {
            token.strip().lower()
            for token in self._settings.follow_up_reference_terms.split(",")
            if token.strip()
        }

        has_reference_term = bool(reference_terms & set(query_tokens))
        has_reference_phrase = any(phrase in lowered for phrase in _REFERENCE_PHRASES)
        is_short_query = len(query_tokens) <= self._settings.follow_up_short_query_token_limit

        if has_reference_term or has_reference_phrase:
            return True
        if similarity_score >= self._settings.follow_up_strong_similarity_threshold:
            return True
        if is_short_query and similarity_score >= self._settings.follow_up_similarity_threshold:
            return True
        return lexical_score > 0.0 and is_short_query

    def _assistant_context_for(
        self,
        anchor_message: str,
        prior_turns: List[Dict[str, Optional[str]]],
    ) -> Optional[str]:
        for turn in reversed(prior_turns):
            if turn.get("user_message") == anchor_message:
                assistant_message = str(turn.get("assistant_message") or "").strip()
                return assistant_message or None
        return None

    def _merge_query(
        self,
        *,
        anchor_message: str,
        assistant_context: Optional[str],
        query: str,
        summary: Optional[str],
    ) -> str:
        parts = [f"Previous question: {anchor_message}"]
        if assistant_context:
            parts.append(f"Previous answer: {assistant_context}")
        if summary and self._settings.follow_up_include_summary:
            parts.append(f"Conversation summary: {summary}")
        parts.append(f"Follow-up question: {query}")
        return "\n\n".join(parts)

    def _reason(self, query: str, similarity_score: float, lexical_score: float) -> str:
        lowered = query.strip().lower()
        if any(phrase in lowered for phrase in _REFERENCE_PHRASES):
            return "reference_phrase"
        if similarity_score >= self._settings.follow_up_strong_similarity_threshold:
            return "strong_similarity"
        if similarity_score >= self._settings.follow_up_similarity_threshold:
            return "similarity"
        if lexical_score > 0.0:
            return "lexical_overlap"
        return "reference_term"
