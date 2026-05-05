from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod
from typing import Any

from app.core.settings import get_settings

logger = logging.getLogger(__name__)
_MARKDOWN_TABLE_RE = re.compile(r"\|.+\|.+\|")


class AnswerFormatter(ABC):
    mode: str

    def __init__(self, llm) -> None:
        self._llm = llm

    @abstractmethod
    async def format(
        self,
        answer: str,
        *,
        instruction: str,
        state: Any = None,
    ) -> str:
        raise NotImplementedError


class _LLMAnswerFormatter(AnswerFormatter):
    async def format(
        self,
        answer: str,
        *,
        instruction: str,
        state: Any = None,
    ) -> str:
        if not answer or not answer.strip():
            return answer
        if not instruction.strip():
            return answer

        citations = getattr(state, "citations", None) if state is not None else None
        citation_lines: list[str] = []
        for item in citations or []:
            if isinstance(item, dict):
                citation_lines.append(str(item.get("document_name") or item.get("api_name") or item.get("model_name") or item.get("source_id") or "source"))
            elif hasattr(item, "document_name"):
                citation_lines.append(str(getattr(item, "document_name", None) or getattr(item, "api_name", None) or getattr(item, "model_name", None) or "source"))
            else:
                citation_lines.append(str(item))
        cited_sources = "\n".join(f"- {line}" for line in citation_lines[:8]) or "- none"

        prompt = f"""
You are reformatting an already-generated enterprise assistant answer.

Presentation mode:
{self.mode}

Original answer:
{answer}

Available sources:
{cited_sources}

Formatting instructions:
{instruction}

Rules:
- Preserve facts, caveats, and cited source references.
- Do not add new facts.
- Output only the rewritten answer.
""".strip()

        return await self._llm.generate(prompt)


class ConciseFormatter(_LLMAnswerFormatter):
    mode = "concise"


class DetailedFormatter(_LLMAnswerFormatter):
    mode = "detailed"

    async def format(
        self,
        answer: str,
        *,
        instruction: str,
        state: Any = None,
    ) -> str:
        if _MARKDOWN_TABLE_RE.search(answer or ""):
            instruction = (
                f"{instruction.rstrip()}\n"
                "Do NOT remove or restructure any markdown tables. Only add surrounding prose."
            ).strip()
        return await super().format(answer, instruction=instruction, state=state)


class AnswerFormatterService:
    _SUPPORTED_MODES = frozenset({"concise", "detailed"})

    def __init__(self, llm) -> None:
        self._llm = llm
        self._settings = get_settings()
        self._formatters: dict[str, AnswerFormatter] = {
            "concise": ConciseFormatter(llm),
            "detailed": DetailedFormatter(llm),
        }

    def enabled(self) -> bool:
        cfg = self._config()
        return bool(
            cfg.get(
                "enabled",
                getattr(self._settings, "answer_view_enabled", True),
            )
        )

    def apply_default_mode(self) -> bool:
        cfg = self._config()
        return bool(cfg.get("apply_default", False))

    def apply_on_cache_hit(self) -> bool:
        cfg = self._config()
        return bool(
            cfg.get(
                "apply_on_cache_hit",
                getattr(self._settings, "answer_view_apply_on_cache_hit", True),
            )
        )

    def default_mode(self) -> str:
        cfg = self._config()
        candidate = str(
            getattr(self._settings, "answer_view_default", None)
            or cfg.get("default")
            or "concise"
        ).strip().lower()
        return candidate if candidate in self._SUPPORTED_MODES else "concise"

    async def format(
        self,
        *,
        answer: str,
        mode: str,
        state: Any = None,
    ) -> tuple[str, bool]:
        normalized_mode = str(mode or "").strip().lower()
        if normalized_mode not in self._SUPPORTED_MODES:
            return answer, False
        if not self.enabled():
            return answer, False
        if (
            normalized_mode == "concise"
            and self._settings.answer_view_preserve_tables
            and _MARKDOWN_TABLE_RE.search(answer or "")
        ):
            logger.info("answer_view_table_preserved", extra={"answer_view": normalized_mode})
            return answer, False

        instruction = self._instruction_for(normalized_mode)
        if not instruction:
            return answer, False

        formatter = self._formatters.get(normalized_mode)
        if formatter is None:
            return answer, False

        try:
            formatted = await formatter.format(
                answer,
                instruction=instruction,
                state=state,
            )
        except Exception:
            logger.exception(
                "answer_view_format_failed",
                extra={"answer_view": normalized_mode},
            )
            return answer, False

        return formatted or answer, True

    def _instruction_for(self, mode: str) -> str:
        cfg = self._config()
        if mode == "concise":
            return str(
                getattr(self._settings, "answer_view_concise_instruction", None)
                or cfg.get("concise_instruction")
                or ""
            ).strip()
        if mode == "detailed":
            return str(
                getattr(self._settings, "answer_view_detailed_instruction", None)
                or cfg.get("detailed_instruction")
                or ""
            ).strip()
        return ""

    def _config(self) -> dict[str, Any]:
        cfg = self._settings.config.get("answer_views", {})
        return cfg if isinstance(cfg, dict) else {}
