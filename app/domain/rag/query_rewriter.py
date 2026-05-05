from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import List

from app.infrastructure.llm.base import BaseLLM

logger = logging.getLogger(__name__)


@dataclass
class QueryRewriteResult:
    original_query: str
    rewritten_queries: List[str]


class QueryRewriter:
    """
    Step 7:
    Rewrites user questions into retrieval-friendly variants.

    Goals:
    - preserve meaning
    - improve recall for semantic + lexical retrieval
    - convert conversational wording into policy-search wording
    - never invent facts
    """

    def __init__(
        self,
        llm: BaseLLM,
        enabled: bool = True,
        max_rewrites: int = 3,
    ) -> None:
        self._llm = llm
        self._enabled = enabled
        self._max_rewrites = max(1, max_rewrites)

    async def rewrite(
        self,
        query: str,
        conversation_history: list[dict] | None = None,
    ) -> QueryRewriteResult:
        query = self._normalize(query)

        logger.info(
            "rewrite_started",
            extra={"component": "QueryRewriter", "enabled": self._enabled, "query": query},
        )

        if not self._enabled or not query:
            logger.info(
                "rewrite_skipped",
                extra={"component": "QueryRewriter", "reason": "disabled_or_empty_query"},
            )
            return QueryRewriteResult(
                original_query=query,
                rewritten_queries=[query] if query else [],
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a retrieval query rewriting assistant for an enterprise policy chatbot. "
                    "Return strict JSON only. "
                    "Do not answer the question. "
                    "Do not add facts. "
                    "Only generate short retrieval-friendly search rewrites. "
                    "Preserve the original intent."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Rewrite this user query into concise retrieval variants.\n\n"
                    f"{self._build_context_block(conversation_history)}"
                    f"User query: {query}\n\n"
                    "Return JSON in this format:\n"
                    "{\n"
                    '  "queries": ["original query", "rewrite 1", "rewrite 2", "rewrite 3"]\n'
                    "}\n\n"
                    "Rules:\n"
                    f"- maximum {self._max_rewrites + 1} items total including original\n"
                    "- no duplicates\n"
                    "- keep policy-related words when present\n"
                    "- convert conversational wording into document-search wording\n"
                    "- examples of useful normalization: 'rules' -> 'policy', 'guidelines' -> 'policy', 'latest rules' -> 'latest policy'\n"
                    "- do not invent policy names unless clearly implied by the user query\n"
                    "- do not include explanations"
                ),
            },
        ]

        try:
            response = await self._llm.generate_chat(
                messages=messages,
                response_format={"type": "json_object"},
                temperature_override=0.0,
            )
            payload = json.loads(response)
            raw_queries = payload.get("queries", [])
            clean_queries = self._clean_queries(query, raw_queries)

            logger.info(
                "rewrite_completed",
                extra={"component": "QueryRewriter", "rewritten_queries": clean_queries},
            )

            return QueryRewriteResult(
                original_query=query,
                rewritten_queries=clean_queries,
            )
        except Exception as exc:
            logger.warning(
                "rewrite_failed",
                extra={"component": "QueryRewriter", "error": str(exc)},
            )
            return QueryRewriteResult(
                original_query=query,
                rewritten_queries=[query],
            )

    def _clean_queries(self, original: str, queries: List[str]) -> List[str]:
        candidates = [original] + [q for q in queries if isinstance(q, str)]
        seen = set()
        final: List[str] = []

        for item in candidates:
            normalized = self._normalize(item)
            if not normalized:
                continue
            key = normalized.casefold()
            if key in seen:
                continue
            seen.add(key)
            final.append(normalized)
            if len(final) >= self._max_rewrites + 1:
                break

        return final or [original]

    def _normalize(self, text: str) -> str:
        return " ".join((text or "").strip().split())

    def _build_context_block(self, conversation_history: list[dict] | None) -> str:
        if not conversation_history:
            return ""

        turns = conversation_history[-2:]
        context_lines = [
            "Prior conversation context (for reference only):",
        ]
        for turn in turns:
            user_turn = self._normalize(str(turn.get("user") or turn.get("user_message") or ""))
            assistant_turn = self._normalize(str(turn.get("assistant") or turn.get("assistant_message") or turn.get("answer") or ""))
            if user_turn:
                context_lines.append(f"User: {user_turn}")
            if assistant_turn:
                context_lines.append(f"Assistant: {assistant_turn}")
        if len(context_lines) == 1:
            return ""
        return "\n".join(context_lines) + "\n\n"
