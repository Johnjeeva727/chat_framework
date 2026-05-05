from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List

from app.domain.rag.citation_builder import CitationBuilder
from app.domain.rag.context_compressor import ContextCompressor
from app.domain.rag.evidence_evaluator import EvidenceEvaluator
from app.domain.rag.models import RetrievedDocument
from app.domain.rag.prompt_builder import PromptBuilder
from app.domain.rag.retriever import Retriever
from app.infrastructure.llm.base import BaseLLM

logger = logging.getLogger(__name__)


def _question_preview(text: str, *, limit: int = 120) -> str:
    normalized = " ".join(str(text or "").split())
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit].rstrip()}... ({len(normalized)} chars)"


@dataclass
class RagAnswer:
    answer: str
    sources: List[RetrievedDocument] = field(default_factory=list)
    citations: List[Dict[str, str]] = field(default_factory=list)
    debug: Dict[str, Any] = field(default_factory=dict)


class RagService:
    """
    Step 8:
    Retrieval + evidence evaluation + compression + grounded answer generation + citations
    """

    def __init__(
        self,
        retriever: Retriever,
        prompt_builder: PromptBuilder,
        llm: BaseLLM,
        evidence_evaluator: EvidenceEvaluator | None = None,
        context_compressor: ContextCompressor | None = None,
        citation_builder: CitationBuilder | None = None,
    ) -> None:
        self._retriever = retriever
        self._prompt_builder = prompt_builder
        self._llm = llm
        self._evidence_evaluator = evidence_evaluator or EvidenceEvaluator()
        self._context_compressor = context_compressor or ContextCompressor()
        self._citation_builder = citation_builder or CitationBuilder()

    async def answer(
        self,
        question: str,
        k: int = 6,
        org_id: str | None = None,
        user_id: str | None = None,
        session_context: dict | None = None,
    ) -> RagAnswer:
        if not question or not question.strip():
            return RagAnswer(
                answer="Please provide a valid question.",
                sources=[],
                citations=[],
                debug={
                    "evidence_reason": "empty_question",
                    "retrieved_docs": 0,
                    "compressed_docs": 0,
                    "avg_score": 0.0,
                    "max_score": 0.0,
                },
            )

        logger.info(
            "rag_answer_started",
            extra={
                "component": "RAG",
                "question_preview": _question_preview(question),
                "k": k,
                "org_id": org_id,
                "user_id": user_id,
            },
        )

        try:
            filters = {"org_id": org_id} if org_id else None
            retrieved_docs: List[RetrievedDocument] = await self._retriever.retrieve(
                query=question,
                k=k,
                filters=filters,
                conversation_history=(session_context or {}).get("conversation_history"),
            )
            logger.info(
                "retrieval_completed",
                extra={
                    "component": "RAG",
                    "retrieved_docs": len(retrieved_docs),
                    "org_id": org_id,
                    "user_id": user_id,
                },
            )
        except Exception as e:
            logger.error(
                "retrieval_failed",
                extra={"component": "RAG", "error": str(e)},
            )
            return RagAnswer(
                answer=(
                    "I could not retrieve relevant knowledge base content for your question "
                    "due to an internal retrieval issue."
                ),
                sources=[],
                citations=[],
                debug={
                    "evidence_reason": "retrieval_failed",
                    "retrieved_docs": 0,
                    "compressed_docs": 0,
                    "avg_score": 0.0,
                    "max_score": 0.0,
                    "error": str(e),
                },
            )

        evidence = self._evidence_evaluator.evaluate(retrieved_docs)

        if not evidence.is_sufficient:
            logger.info(
                "weak_evidence_fallback",
                extra={
                    "component": "RAG",
                    "reason": evidence.reason,
                    "retrieved_docs": len(retrieved_docs),
                },
            )
            return RagAnswer(
                answer=(
                    "I could not find a reliable answer in the available knowledge base "
                    "for your question."
                ),
                sources=retrieved_docs,
                citations=[],
                debug={
                    "evidence_reason": evidence.reason,
                    "retrieved_docs": len(retrieved_docs),
                    "compressed_docs": 0,
                    "avg_score": evidence.average_score,
                    "max_score": evidence.max_score,
                },
            )

        compressed_docs = self._context_compressor.compress(evidence.selected_docs)

        try:
            prompt = self._prompt_builder.build_answer_prompt(
                question=question,
                docs=compressed_docs,
            )
        except Exception as e:
            logger.error(
                "prompt_build_failed",
                extra={"component": "RAG", "error": str(e)},
            )
            return RagAnswer(
                answer="Sorry, something went wrong while preparing the final answer.",
                sources=compressed_docs,
                citations=[],
                debug={
                    "evidence_reason": "prompt_build_failed",
                    "retrieved_docs": len(retrieved_docs),
                    "compressed_docs": len(compressed_docs),
                    "avg_score": evidence.average_score,
                    "max_score": evidence.max_score,
                    "error": str(e),
                },
            )

        try:
            answer_text = await self._llm.generate(prompt)
        except Exception as e:
            logger.error(
                "llm_generation_failed",
                extra={"component": "RAG", "error": str(e)},
            )
            return RagAnswer(
                answer="Sorry, something went wrong while generating the answer.",
                sources=compressed_docs,
                citations=[],
                debug={
                    "evidence_reason": "llm_generation_failed",
                    "retrieved_docs": len(retrieved_docs),
                    "compressed_docs": len(compressed_docs),
                    "avg_score": evidence.average_score,
                    "max_score": evidence.max_score,
                    "error": str(e),
                },
            )

        if not answer_text or not answer_text.strip():
            return RagAnswer(
                answer="I found relevant documents, but could not generate the final answer.",
                sources=compressed_docs,
                citations=[],
                debug={
                    "evidence_reason": "empty_llm_response",
                    "retrieved_docs": len(retrieved_docs),
                    "compressed_docs": len(compressed_docs),
                    "avg_score": evidence.average_score,
                    "max_score": evidence.max_score,
                },
            )

        citations = self._citation_builder.build(compressed_docs)

        logger.info(
            "answer_generated",
            extra={
                "component": "RAG",
                "compressed_docs": len(compressed_docs),
                "citations": len(citations),
                "org_id": org_id,
                "user_id": user_id,
            },
        )

        return RagAnswer(
            answer=answer_text.strip(),
            sources=compressed_docs,
            citations=citations,
            debug={
                "evidence_reason": evidence.reason,
                "retrieved_docs": len(retrieved_docs),
                "compressed_docs": len(compressed_docs),
                "avg_score": evidence.average_score,
                "max_score": evidence.max_score,
            },
        )
