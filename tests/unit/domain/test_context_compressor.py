from app.domain.rag.context_compressor import ContextCompressor
from app.domain.rag.models import RetrievedDocument


def test_context_compressor_truncates_on_sentence_boundary():
    compressor = ContextCompressor(max_docs=2, max_chars_per_doc=28)
    docs = [
        RetrievedDocument(
            id="1",
            score=1.0,
            text="First sentence. Second sentence is long. Third sentence.",
            metadata={},
        )
    ]

    compressed = compressor.compress(docs)
    assert compressed[0].text == "First sentence."


def test_context_compressor_no_mid_word_when_single_sentence_too_long():
    compressor = ContextCompressor(max_docs=1, max_chars_per_doc=19)
    docs = [
        RetrievedDocument(
            id="1",
            score=1.0,
            text="superlongwordwithoutspaces short words here",
            metadata={},
        )
    ]

    compressed = compressor.compress(docs)
    # Should keep a full word, never split mid-word.
    assert compressed[0].text == "superlongwordwithoutspaces"
