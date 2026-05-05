from __future__ import annotations

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Dict, Any, List

logger = logging.getLogger(__name__)


class PromptLoader:
    """
    Loads and builds prompt templates for LLM usage.
    """

    PROMPT_DIR = Path("app/prompts")

    # ==============================
    # LOAD PROMPT FILE
    # ==============================
    @classmethod
    @lru_cache(maxsize=None)
    def load(cls, name: str) -> Dict[str, Any]:
        path = cls.PROMPT_DIR / f"{name}.json"

        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)

        except FileNotFoundError:
            logger.error(
                "prompt_not_found",
                extra={"prompt_name": name, "path": str(path)},
            )
            raise

        except json.JSONDecodeError:
            logger.error(
                "prompt_invalid_json",
                extra={"prompt_name": name, "path": str(path)},
            )
            raise

    # ==============================
    # RENDER PROMPT TEMPLATE
    # ==============================
    @staticmethod
    def render(template: str, variables: Dict[str, Any]) -> str:
        """
        Replace variables in prompt template.
        Example: "Hello {name}" → "Hello John"
        """
        try:
            return template.format(**variables)
        except KeyError as e:
            logger.error(
                "prompt_variable_missing",
                extra={"missing_variable": str(e)},
            )
            raise

    # ==============================
    # 🔥 TOOL SELECTION PROMPT
    # ==============================
    @staticmethod
    def build_tool_selection_prompt(
        user_query: str,
        tools: List[Dict[str, str]],
    ) -> str:
        """
        Build prompt for LLM to decide which tools to call.
        """

        tool_desc = "\n".join(
            [f"{t['name']}: {t['description']}" for t in tools]
        )

        config = PromptLoader.load("tool_selection")
        return PromptLoader.render(
            config["template"],
            {
                "user_query": user_query,
                "tool_descriptions": tool_desc,
            },
        )

    # ==============================
    # 🔥 FINAL RESPONSE PROMPT
    # ==============================
    @staticmethod
    def build_final_response_prompt(
        user_query: str,
        tool_results: List[Dict[str, Any]],
    ) -> str:
        """
        Convert tool outputs into natural language response.
        """

        formatted_results = "\n".join(
            [
                f"Tool: {res.get('tool')}\nResult: {res.get('result')}"
                for res in tool_results
            ]
        )

        config = PromptLoader.load("final_response")
        return PromptLoader.render(
            config["template"],
            {
                "user_query": user_query,
                "tool_results": formatted_results,
            },
        )
