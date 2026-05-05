import pytest

from app.domain.rag.models import RetrievedDocument
from app.domain.rag.prompt_builder import PromptBuilder


@pytest.fixture
def builder():
    return PromptBuilder()


def make_doc(
    id: str,
    score: float,
    text: str,
    metadata: dict | None = None,
):
    return RetrievedDocument(
        id=id,
        score=score,
        text=text,
        metadata=metadata or {},
    )


def test_prompt_includes_system_instructions(builder):
    prompt = builder.build_rag_prompt("What is policy?", [])

    assert PromptBuilder.SYSTEM_INSTRUCTIONS in prompt


def test_prompt_includes_question(builder):
    question = "What is the leave policy?"
    prompt = builder.build_rag_prompt(question, [])

    assert f"USER QUESTION:\n{question}" in prompt


def test_prompt_formats_single_document(builder):
    doc = make_doc(
        "doc-1",
        0.98765,
        "Employees get 24 leaves.",
        {"file_name": "leave-policy.pdf", "folder": "hr"},
    )
    prompt = builder.build_rag_prompt("Leave policy?", [doc])

    assert "[Document 1] (Source: leave-policy.pdf, Folder: hr, Score: 0.988)" in prompt
    assert "Employees get 24 leaves." in prompt


def test_prompt_formats_multiple_documents(builder):
    docs = [
        make_doc("doc-1", 0.9, "First document text.", {"file_name": "first.pdf", "folder": "a"}),
        make_doc("doc-2", 0.8, "Second document text.", {"file_name": "second.pdf", "folder": "b"}),
    ]

    prompt = builder.build_rag_prompt("Test?", docs)

    assert "[Document 1] (Source: first.pdf, Folder: a, Score: 0.900)" in prompt
    assert "[Document 2] (Source: second.pdf, Folder: b, Score: 0.800)" in prompt
    assert "First document text." in prompt
    assert "Second document text." in prompt


def test_prompt_preserves_document_order(builder):
    docs = [
        make_doc("doc-1", 0.9, "AAA"),
        make_doc("doc-2", 0.8, "BBB"),
    ]

    prompt = builder.build_rag_prompt("Test?", docs)

    assert prompt.index("AAA") < prompt.index("BBB")


def test_prompt_handles_empty_context(builder):
    prompt = builder.build_rag_prompt("Test question", [])

    assert "CONTEXT:\nNo relevant documents found." in prompt
    assert "USER QUESTION:\nTest question" in prompt


def test_prompt_score_formatting_three_decimals(builder):
    doc = make_doc("doc-1", 0.123456, "Sample text")
    prompt = builder.build_rag_prompt("Test?", [doc])

    assert "Score: 0.123" in prompt


def test_prompt_returns_string(builder):
    prompt = builder.build_rag_prompt("Test?", [])
    assert isinstance(prompt, str)


def test_prompt_contains_answer_instruction(builder):
    prompt = builder.build_rag_prompt("Test?", [])

    assert "ANSWER:" in prompt


def test_build_answer_prompt_uses_grounded_template(builder):
    doc = make_doc(
        "doc-1",
        0.9,
        "Carry forward rules apply after manager approval.",
        {"source": "policy.pdf", "page_number": 3, "section_title": "Leave"},
    )

    prompt = builder.build_answer_prompt("Can I carry leave forward?", [doc])

    assert "using ONLY the provided context" in prompt
    assert "User question:\nCan I carry leave forward?" in prompt
    assert "[Document 1 | source=policy.pdf | page=3, section=Leave]" in prompt


def test_no_context_prompt_uses_template(builder):
    prompt = builder.build_no_context_prompt("What is the leave policy?")

    assert "No relevant documents were found." in prompt
    assert "User Question: What is the leave policy?" in prompt
