from __future__ import annotations

import logging
from typing import Dict, List, Optional

from app.core.settings import get_settings
from app.domain.memory.context_models import (
    ConversationMessage,
    RelatedConversation,
    RuntimeConversationContext,
)
from app.domain.memory.context_window_manager import ContextWindowManager
from app.domain.memory.follow_up_service import FollowUpService
from app.domain.memory.session_repository import SessionRepository

logger = logging.getLogger(__name__)


class ConversationContextService:
    def __init__(self, session_repo: SessionRepository, llm=None, embeddings=None):
        self._repo = session_repo
        self._llm = llm
        self._settings = get_settings()
        self._follow_up_service = FollowUpService(embeddings=embeddings)
        self._window_manager = ContextWindowManager()

    async def load_history(self, session_id: str, limit: int = 10) -> List[Dict]:
        return await self._repo.get_history(session_id, limit=limit)

    async def load_structured_history(
        self,
        session_id: str,
        limit: int = 10,
    ) -> List[ConversationMessage]:
        history = await self.load_history(session_id, limit=limit)
        return [ConversationMessage.model_validate(item) for item in history]

    async def load_summary(self, session_id: str) -> Optional[str]:
        return await self._repo.get_summary(session_id)

    async def save_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        user_metadata: Optional[Dict[str, object]] = None,
        assistant_metadata: Optional[Dict[str, object]] = None,
    ) -> None:
        await self._repo.append_user_message(
            session_id,
            user_message,
            metadata=user_metadata,
        )
        await self._repo.append_assistant_message(
            session_id,
            assistant_message,
            metadata=assistant_metadata,
        )

    async def build_runtime_context(
        self,
        *,
        session_id: str,
        employee_code: Optional[str],
        current_message: str,
    ) -> RuntimeConversationContext:
        structured_history = await self.load_structured_history(
            session_id,
            limit=self._settings.session_history_turn_limit,
        )
        summary = await self.load_summary(session_id)
        related_conversations = await self._load_related_conversations(
            employee_code=employee_code,
            current_session_id=session_id,
        )
        trimmed_history, tokens_used, truncated = self._window_manager.build_window(
            current_message=current_message,
            history=structured_history,
            summary=summary,
            related_conversations=related_conversations,
        )
        follow_up = await self._follow_up_service.analyze(
            current_message,
            [item.model_dump() for item in trimmed_history],
            summary=summary,
        )
        return RuntimeConversationContext(
            history=trimmed_history,
            summary=summary,
            related_conversations=related_conversations,
            linked_session_ids=[item.session_id for item in related_conversations],
            follow_up=follow_up,
            tokens_used=tokens_used,
            truncated=truncated,
        )

    async def maybe_update_summary(
        self,
        session_id: str,
        history: List[Dict],
    ) -> None:
        trigger_turns = max(1, self._settings.session_summary_trigger_turns)
        if len(history) < trigger_turns * 2:
            return

        summary = await self._generate_summary(history)
        if not summary:
            logger.info(
                "session_summary_skipped",
                extra={"session_id": session_id, "reason": "empty_summary"},
            )
            return

        await self._repo.save_summary(session_id, summary)
        logger.info(
            "session_summary_updated",
            extra={"session_id": session_id, "history_messages": len(history)},
        )

    async def _generate_summary(self, history: List[Dict]) -> Optional[str]:
        recent_turns = max(1, self._settings.session_summary_history_turns) * 2
        recent_history = history[-recent_turns:]
        fallback_summary = self._build_fallback_summary(recent_history)

        if not self._llm:
            return fallback_summary

        conversation = "\n".join(
            f"{item.get('role', 'unknown').capitalize()}: {item.get('content', '').strip()}"
            for item in recent_history
            if item.get("content")
        )

        prompt = (
            "Summarize this active chat session for backend memory. "
            "Keep it under 80 words and include only durable, non-sensitive context. "
            "Do not include passwords, secrets, tokens, account numbers, phone numbers, or email addresses.\n\n"
            f"Conversation:\n{conversation}\n"
        )

        try:
            summary = await self._llm.generate(prompt)
            cleaned = (summary or "").strip()
            return cleaned or fallback_summary
        except Exception:
            logger.exception("session_summary_generation_failed")
            return fallback_summary

    def _build_fallback_summary(self, history: List[Dict]) -> Optional[str]:
        user_messages = [
            item.get("content", "").strip()
            for item in history
            if item.get("role") == "user" and item.get("content")
        ]
        assistant_messages = [
            item.get("content", "").strip()
            for item in history
            if item.get("role") == "assistant" and item.get("content")
        ]

        if not user_messages and not assistant_messages:
            return None

        fragments: List[str] = []
        if user_messages:
            fragments.append(f"Recent user asks: {' | '.join(user_messages[-3:])}")
        if assistant_messages:
            fragments.append(f"Recent assistant responses: {' | '.join(assistant_messages[-2:])}")

        return " ".join(fragments)[:400]

    async def _load_related_conversations(
        self,
        *,
        employee_code: Optional[str],
        current_session_id: str,
    ) -> List[RelatedConversation]:
        if not employee_code:
            return []

        session_ids = await self._repo.get_user_sessions(employee_code)
        related_session_ids = [
            session_id
            for session_id in session_ids
            if session_id != current_session_id
        ]
        related_session_ids = related_session_ids[-self._settings.context_related_sessions_limit :]

        related: List[RelatedConversation] = []
        for session_id in related_session_ids:
            summary = await self.load_summary(session_id)
            related.append(RelatedConversation(session_id=session_id, summary=summary))
        return related
