import json

import pytest

from app.domain.rag.query_rewriter import QueryRewriter


class FakeLLM:
    def __init__(self):
        self.last_messages = None

    async def generate_chat(self, messages, response_format=None, temperature_override=None):
        self.last_messages = messages
        return json.dumps(
            {
                "queries": [
                    "What about India?",
                    "india leave policy",
                ]
            }
        )


@pytest.mark.asyncio
async def test_query_rewriter_uses_conversation_context_for_followup():
    llm = FakeLLM()
    rewriter = QueryRewriter(llm=llm, enabled=True, max_rewrites=3)

    result = await rewriter.rewrite(
        "What about India?",
        conversation_history=[
            {"user": "Tell me leave policy", "assistant": "Here is leave policy summary"},
        ],
    )

    assert "india leave policy" in result.rewritten_queries
    assert "Prior conversation context" in llm.last_messages[1]["content"]
    assert "leave policy" in llm.last_messages[1]["content"].lower()
