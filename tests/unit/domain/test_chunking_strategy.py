import pytest

from app.domain.rag.chunking_strategy import ChunkingStrategy
from app.domain.rag.document_models import ParsedBlock, ParsedDocument


def test_chunking_strategy_splits_large_structured_block_into_multiple_chunks():
    strategy = ChunkingStrategy(max_chars=120, overlap_chars=20, min_chunk_chars=40)
    text = "\n".join(
        [
            "Onsite Relocation Policy",
            "China assignment 12-24 months reimbursement amount is CNY 7200.",
            "Poland assignment 12-24 months reimbursement amount is PLN 2000.",
            "Additional eligibility details and conditions apply.",
            "Employees must submit valid receipts for reimbursement.",
        ]
    )
    parsed_document = ParsedDocument(
        text=text,
        blocks=[ParsedBlock(text=text, block_type="pdf_page", page_number=1)],
        parser_name="PDFParser",
        parse_strategy="page_aware",
    )

    chunks = strategy.chunk_document(parsed_document)

    assert len(chunks) >= 2
    assert all(chunk["text"] for chunk in chunks)


@pytest.mark.parametrize("run_count", [3])
def test_chunking_strategy_is_deterministic_for_same_parsed_document(run_count):
    strategy = ChunkingStrategy(max_chars=120, overlap_chars=20, min_chunk_chars=40)
    text = "\n".join(
        [
            "Travel reimbursement policy",
            "Grade A hotel limit is Rs7,500 per night.",
            "Grade B hotel limit is Rs6,000 per night.",
            "Grade C hotel limit is Rs4,500 per night.",
            "Meals are reimbursable up to the approved per diem.",
        ]
    )
    parsed_document = ParsedDocument(
        text=text,
        blocks=[ParsedBlock(text=text, block_type="table", page_number=1)],
        parser_name="XLSXParser",
        parse_strategy="table_aware",
    )

    runs = [strategy.chunk_document(parsed_document) for _ in range(run_count)]

    baseline_texts = [chunk["text"] for chunk in runs[0]]
    baseline_count = len(runs[0])

    for run in runs[1:]:
        assert len(run) == baseline_count
        assert [chunk["text"] for chunk in run] == baseline_texts
