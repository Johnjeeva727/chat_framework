# app/api/routes/admin.py placeholder
from __future__ import annotations
from typing import List, Dict, Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from app.infrastructure.embeddings.base import BaseEmbeddings
from app.infrastructure.vector_store.base import BaseVectorStore, VectorStoreResult
from app.core.dependency_injection import provide_ingestion_service
from app.domain.services.ingestion_service import IngestionService, IngestionDocument

router = APIRouter()


class VectorTestRequest(BaseModel):
    documents: List[str]
    query: str


class VectorTestResult(BaseModel):
    id: str
    score: float
    metadata: Dict[str, Any]


class VectorTestResponse(BaseModel):
    results: List[VectorTestResult]

class RagIngestDocument(BaseModel):
    id: str
    text: str
    metadata: Dict[str, Any] = Field(default_factory=dict)
    content_type: str | None = None


class RagIngestRequest(BaseModel):
    documents: List[RagIngestDocument]


def _get_embeddings_dependency() -> BaseEmbeddings:
    from app.infrastructure.embeddings.embedding_factory import get_embeddings

    return get_embeddings()


def _get_vector_store_dependency() -> BaseVectorStore:
    from app.infrastructure.vector_store.vector_store_factory import get_vector_store

    return get_vector_store()


def _resolve_dependency(request: Request, provider):
    override = request.app.dependency_overrides.get(provider)
    resolver = override or provider
    return resolver()


@router.post("/admin/vector-test", response_model=VectorTestResponse)
async def vector_test(
    request: Request,
    payload: VectorTestRequest,
):
    embeddings: BaseEmbeddings = _resolve_dependency(request, _get_embeddings_dependency)
    store: BaseVectorStore = _resolve_dependency(request, _get_vector_store_dependency)
    # 1) Embed documents
    docs = payload.documents
    doc_embeddings = await embeddings.embed_documents(docs)

    ids = [f"doc-{i}" for i in range(len(docs))]
    metadatas = [{"text": doc} for doc in docs]

    # 2) Upsert into vector store
    await store.upsert(ids=ids, embeddings=doc_embeddings, metadatas=metadatas)

    # 3) Embed query
    query_embedding = await embeddings.embed_query(payload.query)

    # 4) Search
    results: List[VectorStoreResult] = await store.similarity_search(
        query_embedding=query_embedding,
        k=3,
    )

    return VectorTestResponse(
        results=[
            VectorTestResult(id=r.id, score=r.score, metadata=r.metadata)
            for r in results
        ]
    )

@router.post("/admin/rag-index")
async def rag_index(
    request: Request,
    payload: RagIngestRequest,
):
    ingestion_service: IngestionService = _resolve_dependency(request, provide_ingestion_service)
    docs = [
        IngestionDocument(
            id=d.id,
            text=d.text,
            metadata=d.metadata or {"source": "manual"},
            content_type=d.content_type,
        )
        for d in payload.documents
    ]

    await ingestion_service.index_documents(docs)
    return {"status": "ok", "indexed": len(docs)}
