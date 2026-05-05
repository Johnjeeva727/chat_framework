import pytest

from app.domain.rag.document_models import ParsedBlock, ParsedDocument
from app.domain.services.rag_service import RagService
from app.infrastructure.vector_store.base import VectorStoreResult
from app.infrastructure.vector_store.in_memory import InMemoryVectorStore
from app.observability.token_usage import message_token_count


class FakeEmbeddings:
    async def embed_documents(self, texts):
        return [[float(len(text.split())), 1.0] for text in texts]

    async def embed_query(self, text):
        return [float(len(text.split())), 1.0]


class FakeRedis:
    def __init__(self):
        self.store = {}

    async def get_json(self, key):
        return self.store.get(key)

    async def set_json(self, key, value, ttl_seconds=None):
        self.store[key] = value
        return True


class FakeCacheManager:
    def __init__(self):
        self.redis = FakeRedis()

    async def get_json(self, key):
        return await self.redis.get_json(key)

    async def set_json(self, key, value, ttl_seconds=None):
        return await self.redis.set_json(key, value, ttl_seconds=ttl_seconds)


class FakeLLM:
    def __init__(self):
        self.temperature = 0.3

    async def generate(self, prompt, *, system_prompt=None, response_format=None, temperature_override=None):
        if system_prompt and "preparing retrieval hints" in system_prompt.lower():
            return '{"expanded_query":"meal card monthly limit","filters":{},"anchors":["meal card","monthly limit"]}'
        if system_prompt and "respond with only a decimal number" in system_prompt.lower():
            return "0.95"
        return "NO_ANSWER_FOUND"

    async def generate_chat(self, messages, *, response_format=None, temperature_override=None):
        return '{"rewritten":"meal card monthly limit","changed":false}'


@pytest.mark.asyncio
async def test_rag_hydrates_metadata_only_pdf_table_chunks_before_answer_generation():
    class CapturingLLM(FakeLLM):
        def __init__(self):
            super().__init__()
            self.answer_prompt = ""
            self.answer_system_prompt = ""

        async def generate(self, prompt, *, system_prompt=None, response_format=None, temperature_override=None):
            system_prompt_text = (system_prompt or "").lower()
            if "enterprise hr/it assistant" in system_prompt_text:
                self.answer_prompt = str(prompt)
                self.answer_system_prompt = str(system_prompt)
                return "Meal card monthly limit is INR 2200 according to Meal_Card_Policy.pdf."
            return await super().generate(
                prompt,
                system_prompt=system_prompt,
                response_format=response_format,
                temperature_override=temperature_override,
            )

    class FakeHybridRetriever:
        async def retrieve(self, query, query_embedding, filters=None, k=5):
            return [
                VectorStoreResult(
                    id="meal-card-table",
                    score=0.92,
                    metadata={
                        "file_name": "Meal_Card_Policy.pdf",
                        "source": "policies/Meal_Card_Policy.pdf",
                        "blob_path": "policies/Meal_Card_Policy.pdf",
                        "content_type": "pdf",
                        "page_number": 1,
                        "table_name": "Page 1 Table 1",
                        "content_block_type": "table",
                    },
                    text="policies/Meal_Card_Policy.pdf",
                )
            ]

    class FakeStorageProvider:
        def __init__(self):
            self.downloads = []

        async def download_document(self, source):
            self.downloads.append(source)
            return b"%PDF-1.4 fake"

    class FakeParserFactory:
        def parse(self, content, metadata):
            return ParsedDocument(
                text=(
                    "Meal card policy overview.\n\n"
                    "Table: Page 1 Table 1\n"
                    "Headers: Benefit | Limit\n"
                    "Row 1: Benefit: Meal card; Limit: INR 2200"
                ),
                blocks=[
                    ParsedBlock(
                        text="Meal card policy overview.",
                        block_type="pdf_page",
                        page_number=1,
                        section_title="Benefits",
                        extra_metadata={"content_block_type": "pdf_page"},
                    ),
                    ParsedBlock(
                        text=(
                            "Table: Page 1 Table 1\n"
                            "Headers: Benefit | Limit\n"
                            "Row 1: Benefit: Meal card; Limit: INR 2200"
                        ),
                        block_type="table",
                        page_number=1,
                        section_title="Benefits",
                        extra_metadata={
                            "content_block_type": "table",
                            "table_name": "Page 1 Table 1",
                            "table_context_preserved": True,
                        },
                    ),
                ],
                parser_name="FakeParser",
                parse_strategy="table_aware",
            )

    llm = CapturingLLM()
    storage = FakeStorageProvider()
    service = RagService(
        embeddings=FakeEmbeddings(),
        vector_store=InMemoryVectorStore(),
        llm=llm,
        cache_manager=FakeCacheManager(),
        hybrid_retriever=FakeHybridRetriever(),
        storage_provider=storage,
        parser_factory=FakeParserFactory(),
    )

    answer = await service.get_rag_answer(
        "What is the meal card monthly limit?",
        org_id="ORG-1",
        user_id="USER-1",
    )

    assert answer.has_answer is True
    assert "INR 2200" in answer.answer
    assert storage.downloads == ["policies/Meal_Card_Policy.pdf"]
    assert "Row 1: Benefit: Meal card; Limit: INR 2200" in llm.answer_prompt
    assert "NO_ANSWER_FOUND" in llm.answer_system_prompt
    assert answer.sources[0].document_name == "Meal_Card_Policy.pdf"


def test_rag_build_prompt_context_respects_token_budget(monkeypatch):
    monkeypatch.setattr(
        "app.domain.services.rag_service.llm_request_token_budget",
        lambda _model_name=None: 80,
    )
    service = RagService(
        embeddings=FakeEmbeddings(),
        vector_store=InMemoryVectorStore(),
        llm=FakeLLM(),
        cache_manager=FakeCacheManager(),
    )
    chunks = [
        VectorStoreResult(
            id="alpha",
            score=0.9,
            metadata={"file_name": "alpha.pdf", "text": "alpha " * 120},
            text="alpha " * 120,
        ),
        VectorStoreResult(
            id="beta",
            score=0.8,
            metadata={"file_name": "beta.pdf", "text": "beta " * 120},
            text="beta " * 120,
        ),
    ]
    prompt_template = "Question:\n{question}\n\nContext:\n{context_text}\n\nAnswer:"
    system_prompt = "Answer using only the provided context."

    context = service._build_prompt_context(
        query="What is the policy?",
        chunks=chunks,
        prompt_template=prompt_template,
        system_prompt=system_prompt,
    )
    prompt = prompt_template.format(
        question="What is the policy?",
        context_text=context,
    )
    prompt_tokens = message_token_count(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ],
        model_name=service._llm_model_name(),
    )

    assert prompt_tokens <= 80
    assert "Document:" in context
    assert "alpha" in context
