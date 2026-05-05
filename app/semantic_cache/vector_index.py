from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from threading import Lock
from typing import Any, Sequence

try:  # pragma: no cover - optional ANN acceleration
    import faiss  # type: ignore
except Exception:  # pragma: no cover - optional dependency fallback
    faiss = None

import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class VectorSearchCandidate:
    entry_id: str
    score: float


@dataclass(frozen=True)
class VectorSearchResult:
    candidates: list[VectorSearchCandidate]
    provider: str
    latency_ms: float
    index_size: int


class SemanticVectorIndex(ABC):
    @abstractmethod
    def hydrate(
        self,
        *,
        scope: str,
        embeddings_by_id: dict[str, Sequence[float]],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def upsert(
        self,
        *,
        scope: str,
        entry_id: str,
        embedding: Sequence[float],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def remove(self, *, scope: str, entry_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def query(
        self,
        *,
        scope: str,
        embedding: Sequence[float],
        limit: int,
    ) -> VectorSearchResult:
        raise NotImplementedError

    @abstractmethod
    def scope_size(self, *, scope: str) -> int:
        raise NotImplementedError

    @abstractmethod
    def provider_name(self) -> str:
        raise NotImplementedError


@dataclass
class _ScopeState:
    embeddings_by_id: dict[str, list[float]] = field(default_factory=dict)
    entry_ids: list[str] = field(default_factory=list)
    matrix: np.ndarray | None = None
    faiss_index: Any | None = None
    dimension: int | None = None
    dirty: bool = True


class FaissHnswVectorIndex(SemanticVectorIndex):
    def __init__(
        self,
        *,
        hnsw_m: int,
        ef_search: int,
    ) -> None:
        self._hnsw_m = int(hnsw_m)
        self._ef_search = int(ef_search)
        self._lock = Lock()
        self._states: dict[str, _ScopeState] = {}
        self._provider_name = "faiss_hnsw"

    def hydrate(
        self,
        *,
        scope: str,
        embeddings_by_id: dict[str, Sequence[float]],
    ) -> None:
        with self._lock:
            state = self._states.setdefault(scope, _ScopeState())
            state.embeddings_by_id = {
                entry_id: [float(value) for value in embedding]
                for entry_id, embedding in embeddings_by_id.items()
                if embedding
            }
            state.dirty = True

    def upsert(
        self,
        *,
        scope: str,
        entry_id: str,
        embedding: Sequence[float],
    ) -> None:
        vector = [float(value) for value in embedding]
        if not vector:
            return
        with self._lock:
            state = self._states.setdefault(scope, _ScopeState())
            if entry_id in state.embeddings_by_id:
                state.embeddings_by_id[entry_id] = vector
                state.dirty = True
                return
            state.embeddings_by_id[entry_id] = vector
            if state.faiss_index is None or state.dirty:
                state.dirty = True
                return
            if state.dimension != len(vector):
                state.dirty = True
                return
            try:
                matrix = np.asarray([vector], dtype="float32")
                state.faiss_index.add(matrix)
                state.entry_ids.append(entry_id)
                state.matrix = (
                    np.vstack([state.matrix, matrix])
                    if state.matrix is not None
                    else matrix
                )
            except Exception:
                logger.exception(
                    "semantic_cache_index_incremental_add_failed",
                    extra={"scope": scope, "entry_id": entry_id},
                )
                state.dirty = True

    def remove(self, *, scope: str, entry_id: str) -> None:
        with self._lock:
            state = self._states.get(scope)
            if state is None:
                return
            if entry_id in state.embeddings_by_id:
                state.embeddings_by_id.pop(entry_id, None)
                state.dirty = True

    def query(
        self,
        *,
        scope: str,
        embedding: Sequence[float],
        limit: int,
    ) -> VectorSearchResult:
        started_at = time.perf_counter()
        with self._lock:
            state = self._states.setdefault(scope, _ScopeState())
            self._ensure_built(scope=scope, state=state)
            if state.faiss_index is None or not state.entry_ids:
                return VectorSearchResult(
                    candidates=[],
                    provider=self._provider_name,
                    latency_ms=(time.perf_counter() - started_at) * 1000.0,
                    index_size=0,
                )

            query_matrix = np.asarray([[float(value) for value in embedding]], dtype="float32")
            distances, indices = state.faiss_index.search(query_matrix, max(int(limit), 1))
            candidates: list[VectorSearchCandidate] = []
            for score, index_position in zip(distances[0], indices[0]):
                if index_position < 0 or index_position >= len(state.entry_ids):
                    continue
                candidates.append(
                    VectorSearchCandidate(
                        entry_id=state.entry_ids[index_position],
                        score=float(score),
                    )
                )
            return VectorSearchResult(
                candidates=candidates,
                provider=self._provider_name,
                latency_ms=(time.perf_counter() - started_at) * 1000.0,
                index_size=len(state.entry_ids),
            )

    def scope_size(self, *, scope: str) -> int:
        with self._lock:
            state = self._states.get(scope)
            if state is None:
                return 0
            return len(state.embeddings_by_id)

    def provider_name(self) -> str:
        return self._provider_name

    def _ensure_built(self, *, scope: str, state: _ScopeState) -> None:
        if not state.dirty and state.faiss_index is not None:
            return

        vectors = list(state.embeddings_by_id.items())
        state.entry_ids = [entry_id for entry_id, _ in vectors]
        if not vectors:
            state.faiss_index = None
            state.matrix = None
            state.dimension = None
            state.dirty = False
            return

        first_vector = vectors[0][1]
        dimension = len(first_vector)
        matrix = np.asarray([vector for _, vector in vectors], dtype="float32")
        if matrix.ndim != 2 or matrix.shape[1] != dimension:
            state.faiss_index = None
            state.matrix = None
            state.dimension = None
            state.dirty = False
            return

        index = faiss.IndexHNSWFlat(dimension, self._hnsw_m, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = self._ef_search
        index.add(matrix)
        state.faiss_index = index
        state.matrix = matrix
        state.dimension = dimension
        state.dirty = False
        logger.debug(
            "semantic_cache_index_built",
            extra={
                "scope": scope,
                "provider": self._provider_name,
                "dimension": dimension,
                "entry_count": len(state.entry_ids),
            },
        )


class BruteForceVectorIndex(SemanticVectorIndex):
    def __init__(self) -> None:
        self._lock = Lock()
        self._provider_name = "brute_force"
        self._embeddings_by_scope: dict[str, dict[str, list[float]]] = {}

    def hydrate(
        self,
        *,
        scope: str,
        embeddings_by_id: dict[str, Sequence[float]],
    ) -> None:
        with self._lock:
            self._embeddings_by_scope[scope] = {
                entry_id: [float(value) for value in embedding]
                for entry_id, embedding in embeddings_by_id.items()
                if embedding
            }

    def upsert(
        self,
        *,
        scope: str,
        entry_id: str,
        embedding: Sequence[float],
    ) -> None:
        with self._lock:
            self._embeddings_by_scope.setdefault(scope, {})[entry_id] = [
                float(value) for value in embedding
            ]

    def remove(self, *, scope: str, entry_id: str) -> None:
        with self._lock:
            self._embeddings_by_scope.get(scope, {}).pop(entry_id, None)

    def query(
        self,
        *,
        scope: str,
        embedding: Sequence[float],
        limit: int,
    ) -> VectorSearchResult:
        started_at = time.perf_counter()
        with self._lock:
            scoped = self._embeddings_by_scope.get(scope, {})
            if not scoped:
                return VectorSearchResult(
                    candidates=[],
                    provider=self._provider_name,
                    latency_ms=(time.perf_counter() - started_at) * 1000.0,
                    index_size=0,
                )
            scored = [
                VectorSearchCandidate(
                    entry_id=entry_id,
                    score=sum(left * right for left, right in zip(embedding, vector)),
                )
                for entry_id, vector in scoped.items()
            ]
        scored.sort(key=lambda item: item.score, reverse=True)
        return VectorSearchResult(
            candidates=scored[: max(int(limit), 1)],
            provider=self._provider_name,
            latency_ms=(time.perf_counter() - started_at) * 1000.0,
            index_size=len(scoped),
        )

    def scope_size(self, *, scope: str) -> int:
        with self._lock:
            return len(self._embeddings_by_scope.get(scope, {}))

    def provider_name(self) -> str:
        return self._provider_name


def build_semantic_vector_index(
    *,
    provider_name: str,
    hnsw_m: int,
    ef_search: int,
) -> SemanticVectorIndex:
    normalized = str(provider_name or "").strip().lower()
    if normalized == "faiss_hnsw" and faiss is not None:
        return FaissHnswVectorIndex(
            hnsw_m=hnsw_m,
            ef_search=ef_search,
        )
    return BruteForceVectorIndex()
