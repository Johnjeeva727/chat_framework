from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from typing import Any, Sequence

logger = logging.getLogger(__name__)

_WHITESPACE_PATTERN = re.compile(r"\s+")
_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class NormalizedEmbedding:
    values: list[float]
    norm: float
    dimensions: int
    zero_vector: bool = False


@dataclass(frozen=True)
class SimilarityComputation:
    score: float
    raw_score: float
    left_norm: float
    right_norm: float
    dimensions: int
    zero_vector: bool = False
    dimension_mismatch: bool = False


def normalize_embedding_text(text: str) -> str:
    return _WHITESPACE_PATTERN.sub(" ", (text or "").strip())


def normalize_lexical_text(text: str) -> str:
    return _WHITESPACE_PATTERN.sub(" ", (text or "").strip().lower())


def lexical_token_set(text: str) -> set[str]:
    return set(_TOKEN_PATTERN.findall(normalize_lexical_text(text)))


def normalize_embedding(
    embedding: Sequence[float] | None,
    *,
    precision: int | None = None,
    logger_instance: logging.Logger | None = None,
    log_context: dict[str, Any] | None = None,
) -> NormalizedEmbedding:
    values = [float(value) for value in (embedding or [])]
    if not values:
        return NormalizedEmbedding(values=[], norm=0.0, dimensions=0, zero_vector=True)

    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        _log_zero_vector(
            logger_instance=logger_instance or logger,
            log_context=log_context,
            dimensions=len(values),
        )
        return NormalizedEmbedding(
            values=[],
            norm=0.0,
            dimensions=len(values),
            zero_vector=True,
        )

    normalized = [value / norm for value in values]
    if precision is not None:
        normalized = [round(value, precision) for value in normalized]
    return NormalizedEmbedding(
        values=normalized,
        norm=norm,
        dimensions=len(values),
        zero_vector=False,
    )


def cosine_similarity(
    left: Sequence[float] | None,
    right: Sequence[float] | None,
    *,
    logger_instance: logging.Logger | None = None,
    log_context: dict[str, Any] | None = None,
) -> SimilarityComputation:
    left_values = [float(value) for value in (left or [])]
    right_values = [float(value) for value in (right or [])]
    left_dimensions = len(left_values)
    right_dimensions = len(right_values)

    if not left_values or not right_values:
        return SimilarityComputation(
            score=0.0,
            raw_score=0.0,
            left_norm=_vector_norm(left_values),
            right_norm=_vector_norm(right_values),
            dimensions=min(left_dimensions, right_dimensions),
            zero_vector=not left_values or not right_values,
            dimension_mismatch=left_dimensions != right_dimensions,
        )

    if left_dimensions != right_dimensions:
        return SimilarityComputation(
            score=0.0,
            raw_score=0.0,
            left_norm=_vector_norm(left_values),
            right_norm=_vector_norm(right_values),
            dimensions=min(left_dimensions, right_dimensions),
            zero_vector=False,
            dimension_mismatch=True,
        )

    left_norm = _vector_norm(left_values)
    right_norm = _vector_norm(right_values)
    if left_norm == 0.0 or right_norm == 0.0:
        _log_zero_vector(
            logger_instance=logger_instance or logger,
            log_context=log_context,
            dimensions=left_dimensions,
            left_norm=left_norm,
            right_norm=right_norm,
        )
        return SimilarityComputation(
            score=0.0,
            raw_score=0.0,
            left_norm=left_norm,
            right_norm=right_norm,
            dimensions=left_dimensions,
            zero_vector=True,
            dimension_mismatch=False,
        )

    raw_score = sum(left_value * right_value for left_value, right_value in zip(left_values, right_values))
    raw_score = raw_score / (left_norm * right_norm)
    score = max(0.0, min(1.0, raw_score))
    return SimilarityComputation(
        score=score,
        raw_score=raw_score,
        left_norm=left_norm,
        right_norm=right_norm,
        dimensions=left_dimensions,
        zero_vector=False,
        dimension_mismatch=False,
    )


def _vector_norm(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return math.sqrt(sum(float(value) * float(value) for value in values))


def _log_zero_vector(
    *,
    logger_instance: logging.Logger,
    log_context: dict[str, Any] | None,
    dimensions: int,
    left_norm: float = 0.0,
    right_norm: float = 0.0,
) -> None:
    logger_instance.warning(
        "semantic_similarity_zero_vector",
        extra={
            **(log_context or {}),
            "semantic_debug": {
                "dimensions": dimensions,
                "left_norm": left_norm,
                "right_norm": right_norm,
                "zero_vector": True,
            },
        },
    )
