# tests/test_chunking.py
"""Tests unitaires ciblés pour le chunking.

On teste uniquement la logique qui peut casser silencieusement :
- le découpage en phrases
- le format des chunk_id
- la garantie de ne pas couper au milieu d'une phrase
"""
import pytest

from assistant_surete_nucleaire.ingestion.chunking import (
    Chunk,
    chunk_document,
    split_into_sentences,
)
from assistant_surete_nucleaire.ingestion.loaders import RawDocument


def _make_doc(pages_with_numbers):
    return RawDocument(
        doc_id="doc",
        source_path="/fake/path.pdf",
        title="Test Document",
        pages=[text for _, text in pages_with_numbers],
        pages_with_numbers=pages_with_numbers,
    )


@pytest.mark.parametrize(
    "text,expected_count",
    [
        ("Une phrase.", 1),
        ("Deux phrases. Deux phrases.", 2),
        ("Trois phrases. Trois phrases. Trois phrases.", 3),
    ],
)
def test_split_into_sentences_returns_expected_count(text, expected_count):
    assert len(split_into_sentences(text)) == expected_count


def test_split_into_sentences_handles_terminators():
    sentences = split_into_sentences("Question ? Exclamation ! Affirmation.")
    assert len(sentences) == 3
    assert all(s.endswith(("?", "!", ".")) for s in sentences)


def test_chunk_document_chunk_id_format():
    doc = _make_doc([(1, "Contenu.")])
    chunk = chunk_document(doc)[0]
    assert chunk.chunk_id.startswith(f"{doc.doc_id}::p1::c")


def test_chunk_document_does_not_split_mid_sentence():
    doc = _make_doc([(1, " ".join(f"Phrase numéro {i}." for i in range(30)))])
    for chunk in chunk_document(doc):
        assert chunk.text.rstrip()[-1] in ".!?"