from app.domain.rag.evidence_evaluator import EvidenceEvaluator
from app.domain.rag.models import RetrievedDocument


def _doc(score: float, metadata: dict):
    return RetrievedDocument(
        id=f"doc-{score}",
        score=score,
        text="sample",
        metadata=metadata,
    )


def test_evidence_is_sufficient_only_with_strong_signal():
    evaluator = EvidenceEvaluator(min_docs=1, min_average_score=0.2, min_max_score=0.3)

    weak = evaluator.evaluate(
        [
            _doc(0.9, {"fusion_score": 0.0, "rerank_score": 0.1}),
        ]
    )
    assert weak.is_sufficient is False

    strong = evaluator.evaluate(
        [
            _doc(0.9, {"fusion_score": 0.4, "rerank_score": 0.7}),
        ]
    )
    assert strong.is_sufficient is True
