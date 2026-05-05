from __future__ import annotations

from typing import List

from app.core.prompt_loader import PromptLoader
from app.domain.rag.models import RetrievedDocument


class PromptBuilder:
    """
    Hybrid RAG Prompt Builder

    Improvements:
    - Allows reasoning when context is partial
    - Supports comparison queries
    - Still prioritizes document grounding
    """

    # =========================================================
    # 🔥 UPDATED SYSTEM INSTRUCTIONS
    # =========================================================

    SYSTEM_INSTRUCTIONS = PromptLoader.load("rag_system_instructions")["template"]

    # =========================================================
    # MAIN RAG PROMPT
    # =========================================================

    def build_rag_prompt(
        self,
        question: str,
        contexts: List[RetrievedDocument],
    ) -> str:

        context_block = self._build_context_block(contexts)

        prompt = PromptLoader.render(
            PromptLoader.load("rag_context_answer")["template"],
            {
                "system_instructions": self.SYSTEM_INSTRUCTIONS,
                "context_block": context_block,
                "question": question,
            },
        )

        return prompt

    def build_answer_prompt(
        self,
        question: str,
        docs: List[RetrievedDocument],
    ) -> str:
        context_blocks: List[str] = []

        for idx, doc in enumerate(docs, start=1):
            meta = doc.metadata or {}
            source = meta.get("source") or meta.get("file_name") or "unknown_source"
            page = meta.get("page_number")
            section = meta.get("section_title")
            sheet = meta.get("sheet_name")

            location_parts = []
            if page is not None:
                location_parts.append(f"page={page}")
            if section:
                location_parts.append(f"section={section}")
            if sheet:
                location_parts.append(f"sheet={sheet}")

            location_text = ", ".join(location_parts) if location_parts else "location=unknown"

            context_blocks.append(
                f"[Document {idx} | source={source} | {location_text}]\n{doc.text}"
            )

        context_text = "\n\n".join(context_blocks)

        return PromptLoader.render(
            PromptLoader.load("rag_grounded_answer")["template"],
            {
                "question": question,
                "context_text": context_text,
            },
        )
    # =========================================================
    # 🔥 IMPROVED FALLBACK PROMPT
    # =========================================================

    def build_no_context_prompt(self, question: str) -> str:
        return PromptLoader.render(
            PromptLoader.load("rag_no_context")["template"],
            {"question": question},
        )

    # =========================================================
    # CONTEXT FORMATTER
    # =========================================================

    def _build_context_block(
        self,
        contexts: List[RetrievedDocument],
        max_docs: int = 5,
    ) -> str:

        if not contexts:
            return "No relevant documents found."

        lines = []

        for i, doc in enumerate(contexts[:max_docs]):
            source = doc.metadata.get("file_name", "unknown")
            folder = doc.metadata.get("folder", "unknown")

            lines.append(
                f"[Document {i+1}] "
                f"(Source: {source}, Folder: {folder}, Score: {doc.score:.3f})"
            )
            lines.append(doc.text.strip())
            lines.append("")

        return "\n".join(lines).strip()
