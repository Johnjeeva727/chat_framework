import pytest
from app.domain.services.nlu_service import NLUService


@pytest.mark.asyncio
async def test_nlu_classify_hr_intent():

    nlu = NLUService()

    result = await nlu.classify("How many leaves do I have")

    assert result is not None


@pytest.mark.asyncio
async def test_nlu_classify_policy_intent():

    nlu = NLUService()

    result = await nlu.classify("What is the travel reimbursement policy")

    assert result is not None


@pytest.mark.asyncio
async def test_nlu_classify_it_intent():

    nlu = NLUService()

    result = await nlu.classify("My laptop is not working")

    assert result is not None


@pytest.mark.asyncio
async def test_nlu_classify_smalltalk():

    nlu = NLUService()

    result = await nlu.classify("Hello how are you")

    assert result is not None


@pytest.mark.asyncio
async def test_nlu_multiple_intents():

    nlu = NLUService()

    result = await nlu.classify("Check leave balance and laptop issue")

    assert result is not None


@pytest.mark.asyncio
async def test_nlu_empty_input():

    nlu = NLUService()

    result = await nlu.classify("")

    assert result is not None


@pytest.mark.asyncio
async def test_nlu_long_input():

    nlu = NLUService()

    msg = "leave " * 200

    result = await nlu.classify(msg)

    assert result is not None


@pytest.mark.asyncio
async def test_nlu_special_characters():

    nlu = NLUService()

    result = await nlu.classify("@@ leave ??")

    assert result is not None


@pytest.mark.asyncio
async def test_nlu_output_has_intents():

    nlu = NLUService()

    result = await nlu.classify("leave balance")

    assert hasattr(result, "intents")


@pytest.mark.asyncio
async def test_nlu_output_has_subintents():

    nlu = NLUService()

    result = await nlu.classify("apply leave tomorrow")

    assert hasattr(result, "sub_intents")

def test_nlu_generic_fallback_is_safe():
    nlu = NLUService()

    result = nlu._fallback_generic()

    assert result.high_level_intent == "GENERIC"
    assert result.sub_intents["GENERIC"] == ["GENERAL_QUERY"]


@pytest.mark.asyncio
async def test_nlu_rescue_classification_promotes_actionable_intent():
    class StubLLM:
        def __init__(self):
            self.calls = 0

        async def generate(self, prompt, *, system_prompt=None, response_format=None, temperature_override=None):
            self.calls += 1
            if self.calls == 1:
                return '{"intents":["GENERIC"],"sub_intents":{"GENERIC":["GENERAL_QUERY"]},"confidence":0.4,"extracted_entities":{}}'
            return '{"intents":["HR"],"sub_intents":{"HR":["EMPLOYEE_DATA"]},"confidence":0.96,"extracted_entities":{}}'

    nlu = NLUService()
    nlu.llm = StubLLM()

    result = await nlu.classify("What is my name?")

    assert result.high_level_intent == "HR"
    assert result.sub_intents["HR"] == ["EMPLOYEE_DATA"]


@pytest.mark.asyncio
async def test_nlu_rescue_classification_handles_name_query_without_punctuation():
    class StubLLM:
        def __init__(self):
            self.calls = 0

        async def generate(self, prompt, *, system_prompt=None, response_format=None, temperature_override=None):
            self.calls += 1
            if self.calls == 1:
                return '{"intents":["GENERIC"],"sub_intents":{"GENERIC":["GENERAL_QUERY"]},"confidence":0.4,"extracted_entities":{}}'
            return '{"intents":["HR"],"sub_intents":{"HR":["EMPLOYEE_DATA"]},"confidence":0.96,"extracted_entities":{}}'

    nlu = NLUService()
    nlu.llm = StubLLM()

    result = await nlu.classify("What is my name")

    assert result.high_level_intent == "HR"
    assert result.sub_intents["HR"] == ["EMPLOYEE_DATA"]


@pytest.mark.asyncio
async def test_nlu_rescue_classification_promotes_policy_for_enterprise_docs():
    class StubLLM:
        def __init__(self):
            self.calls = 0

        async def generate(self, prompt, *, system_prompt=None, response_format=None, temperature_override=None):
            self.calls += 1
            if self.calls == 1:
                return '{"intents":["GENERIC"],"sub_intents":{"GENERIC":["GENERAL_QUERY"]},"confidence":0.4,"extracted_entities":{}}'
            return '{"intents":["POLICY"],"sub_intents":{"POLICY":["SEARCH_POLICY"]},"confidence":0.93,"extracted_entities":{}}'

    nlu = NLUService()
    nlu.llm = StubLLM()

    result = await nlu.classify("How to apply for WSS")

    assert result.high_level_intent == "POLICY"
    assert result.sub_intents["POLICY"] == ["SEARCH_POLICY"]


@pytest.mark.asyncio
async def test_nlu_rescue_prompt_discourages_payroll_for_policy_style_advance_queries():
    class StubLLM:
        async def generate(self, prompt, *, system_prompt=None, response_format=None, temperature_override=None):
            assert "Do NOT choose HR/PAYROLL for policy-style requests about travel, relocation, advances" in system_prompt
            return '{"intents":["POLICY"],"sub_intents":{"POLICY":["SEARCH_POLICY"]},"confidence":0.93,"extracted_entities":{}}'

    nlu = NLUService()
    nlu.llm = StubLLM()

    result = await nlu._rescue_classify("One Time settlement advance for new zealand")

    assert result["intents"] == ["POLICY"]
