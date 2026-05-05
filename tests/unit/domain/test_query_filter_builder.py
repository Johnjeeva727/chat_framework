import json

import pytest

from app.domain.rag.query_filter_builder import QueryFilterBuilder


class FakeLLM:
    async def generate_chat(self, messages, response_format=None, temperature_override=None):
        return json.dumps(
            {
                "policy_type": "relocation",
                "country": "china",
                "region": None,
                "department": None,
            }
        )


@pytest.mark.asyncio
async def test_query_filter_builder_uses_llm_and_applies_defaults():
    builder = QueryFilterBuilder(llm=FakeLLM())

    result = await builder.build(
        "can you tell me reimbursement for china in onsite relocation policy"
    )

    assert result is not None
    assert "$and" in result

    flattened = {}
    for item in result["$and"]:
        for key, value in item.items():
            flattened[key] = value["$eq"]

    assert flattened["country"] == "china"
    assert flattened["policy_type"] == "relocation"
    assert flattened["is_latest"] is True


@pytest.mark.asyncio
async def test_query_filter_builder_without_llm_returns_none():
    builder = QueryFilterBuilder(llm=None)
    result = await builder.build("leave policy for india")
    assert result is None
