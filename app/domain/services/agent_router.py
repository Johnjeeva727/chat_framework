from app.domain.langgraph.state import LangGraphState
from app.domain.services.intent_schema import IntentSchema


class AgentRouter:
    async def route(self, state: LangGraphState, intent: IntentSchema):
        """Route domain intents to the generic framework entry points."""
        if not intent.intents:
            return "No intent detected"

        if intent.high_level_intent == "SMALL_TALK":
            return "Hello! How can I help you?"

        return "No domain agent is registered. Add your own implementation to extend this framework."
