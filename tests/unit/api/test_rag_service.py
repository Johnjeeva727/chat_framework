import pytest

from app.domain.rag.rag_service import RagService, RagAnswer
from app.domain.rag.models import RetrievedDocument


# =====================================================
# Helpers
# =====================================================

def make_doc(id: str, score: float, text: str):
    return RetrievedDocument(
        id=id,
        score=score,
        text=text,
        metadata={"fusion_score": score}
    )


# =====================================================
# Fake Dependencies
# =====================================================

class FakeRetriever:
    async def retrieve(self, query: str, k: int = 5, filters=None, conversation_history=None):
        return [
            make_doc("doc-1", 0.9, "Context A"),
            make_doc("doc-2", 0.8, "Context B"),
        ]


class FakePromptBuilder:
    def build_answer_prompt(self, question, docs):
        return "FAKE_PROMPT"


class FakeLLM:
    async def generate(self, prompt: str, **kwargs):
        return "Generated answer"


# =====================================================
# TEST CASES
# =====================================================

@pytest.mark.asyncio
async def test_rag_service_returns_rag_answer():
    service = RagService(
        retriever=FakeRetriever(),
        prompt_builder=FakePromptBuilder(),
        llm=FakeLLM(),
    )

    result = await service.answer("Test question")

    assert isinstance(result, RagAnswer)
    assert result.answer == "Generated answer"
    assert len(result.sources) == 2


@pytest.mark.asyncio
async def test_rag_service_propagates_sources():
    service = RagService(
        retriever=FakeRetriever(),
        prompt_builder=FakePromptBuilder(),
        llm=FakeLLM(),
    )

    result = await service.answer("Test question")

    assert result.sources[0].id == "doc-1"
    assert result.sources[1].id == "doc-2"


@pytest.mark.asyncio
async def test_rag_service_passes_k_to_retriever():
    called_k = None

    class TrackRetriever(FakeRetriever):
        async def retrieve(self, query: str, k: int = 5, filters=None, conversation_history=None):
            nonlocal called_k
            called_k = k
            return []

    service = RagService(
        retriever=TrackRetriever(),
        prompt_builder=FakePromptBuilder(),
        llm=FakeLLM(),
    )

    await service.answer("Test question", k=10)

    assert called_k == 10


@pytest.mark.asyncio
async def test_rag_service_calls_prompt_builder():
    called = False

    class TrackPromptBuilder(FakePromptBuilder):
        def build_answer_prompt(self, question, docs):
            nonlocal called
            called = True
            return "PROMPT"

    service = RagService(
        retriever=FakeRetriever(),
        prompt_builder=TrackPromptBuilder(),
        llm=FakeLLM(),
    )

    await service.answer("Test question")

    assert called is True


@pytest.mark.asyncio
async def test_rag_service_calls_llm():
    called = False

    class TrackLLM(FakeLLM):
        async def generate(self, prompt: str, **kwargs):
            nonlocal called
            called = True
            return "Answer"

    service = RagService(
        retriever=FakeRetriever(),
        prompt_builder=FakePromptBuilder(),
        llm=TrackLLM(),
    )

    await service.answer("Test question")

    assert called is True


@pytest.mark.asyncio
async def test_rag_service_handles_empty_docs():
    class EmptyRetriever(FakeRetriever):
        async def retrieve(self, query: str, k: int = 5, filters=None, conversation_history=None):
            return []

    service = RagService(
        retriever=EmptyRetriever(),
        prompt_builder=FakePromptBuilder(),
        llm=FakeLLM(),
    )

    result = await service.answer("Test question")

    assert isinstance(result.answer, str)
    assert result.sources == []


@pytest.mark.asyncio
async def test_rag_service_propagates_retriever_error():
    class FailingRetriever:
        async def retrieve(self, query: str, k: int = 5, filters=None, conversation_history=None):
            raise Exception("Retriever failure")

    service = RagService(
        retriever=FailingRetriever(),
        prompt_builder=FakePromptBuilder(),
        llm=FakeLLM(),
    )

    result = await service.answer("Test question")

    assert "internal retrieval issue" in result.answer
    assert result.debug["evidence_reason"] == "retrieval_failed"


@pytest.mark.asyncio
async def test_rag_service_propagates_llm_error():
    class FailingLLM:
        async def generate(self, prompt: str, **kwargs):
            raise Exception("LLM failure")

    service = RagService(
        retriever=FakeRetriever(),
        prompt_builder=FakePromptBuilder(),
        llm=FailingLLM(),
    )

    result = await service.answer("Test question")

    assert "generating the answer" in result.answer
    assert result.debug["evidence_reason"] == "llm_generation_failed"
