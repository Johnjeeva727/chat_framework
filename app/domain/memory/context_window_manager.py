from __future__ import annotations

import re
from typing import Dict, List, Tuple

from app.core.settings import get_settings
from app.domain.memory.context_models import ConversationMessage, RelatedConversation
from app.observability.token_usage import _TokenUsageTracker


class ContextWindowManager:
    def __init__(self) -> None:
        self._settings = get_settings()
        self._token_tracker = _TokenUsageTracker()

    def build_window(
        self,
        *,
        current_message: str,
        history: List[ConversationMessage],
        summary: str | None,
        related_conversations: List[RelatedConversation],
    ) -> Tuple[List[ConversationMessage], int, bool]:
        token_budget = self._settings.context_window_token_budget
        selected: List[ConversationMessage] = []
        consumed = 0
        truncated = False

        recent_limit = max(1, self._settings.context_window_recent_turns) * 2
        recent_history = history[-recent_limit:]
        older_history = history[:-recent_limit]

        for message in recent_history:
            message_tokens = self._token_cost(message.content)
            if consumed + message_tokens > token_budget:
                truncated = True
                break
            selected.append(message)
            consumed += message_tokens

        if consumed < token_budget and older_history:
            ranked_older = sorted(
                older_history,
                key=lambda item: self._relevance_score(current_message, item.content),
                reverse=True,
            )
            for message in ranked_older:
                message_tokens = self._token_cost(message.content)
                if consumed + message_tokens > token_budget:
                    truncated = True
                    continue
                if message in selected:
                    continue
                selected.append(message)
                consumed += message_tokens

        if consumed < token_budget and summary:
            summary_tokens = self._token_cost(summary)
            if consumed + summary_tokens > token_budget:
                truncated = True

        if consumed < token_budget and related_conversations:
            for related in related_conversations[: self._settings.context_related_sessions_limit]:
                if not related.summary:
                    continue
                related_tokens = self._token_cost(related.summary)
                if consumed + related_tokens > token_budget:
                    truncated = True
                    break
                consumed += related_tokens

        selected.sort(key=lambda item: item.timestamp or "")
        return selected, consumed, truncated

    def _relevance_score(self, current_message: str, candidate: str) -> int:
        current_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", (current_message or "").lower())
            if token
        }
        candidate_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", (candidate or "").lower())
            if token
        }
        return len(current_tokens & candidate_tokens)

    def _token_cost(self, value: str) -> int:
        return self._token_tracker.count_text(value or "")
