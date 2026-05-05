from __future__ import annotations

from typing import Dict, Optional

from app.core.prompt_loader import PromptLoader


class MetadataFilter:
    """
    Metadata filtering for RAG (NON-HARDCODED VERSION)

    Philosophy:
    - Do NOT hardcode keyword → folder
    - Let embeddings handle semantic matching
    - Metadata is optional, not mandatory
    """

    @staticmethod
    def build_filter(query: str) -> Optional[Dict]:
        """
        Default: No filtering

        Why?
        - We want full semantic retrieval across all documents
        - LLM will pick correct context

        Returns:
            None → search across all folders
        """
        return None

    # =========================================================
    # OPTIONAL (FUTURE - LLM BASED CLASSIFICATION)
    # =========================================================

    @staticmethod
    def build_filter_with_llm(query: str, llm) -> Optional[Dict]:
        """
        Optional advanced approach:
        Use LLM to classify query → domain → folder

        This is better than hardcoding
        """

        prompt = PromptLoader.render(
            PromptLoader.load("metadata_filter_classifier")["template"],
            {"query": query},
        )

        try:
            response = llm.generate(prompt).strip()

            if response in [
                "Leave",
                "Travel and Relocation",
                "Compensation and Benefits",
            ]:
                return {"folder": response}

        except Exception:
            pass

        return None
