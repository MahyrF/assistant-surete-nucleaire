# tests/test_api.py
"""Tests unitaires pour l'API (confidence gate, réécriture).

On mocke retriever/generator/checker/rewriter pour tester uniquement la
logique de chat() sans dépendre d'Ollama ni des index sur disque.
"""
from unittest.mock import patch, MagicMock

import pytest

from assistant_surete_nucleaire.api.main import ChatRequest, chat
from assistant_surete_nucleaire.config import config
from assistant_surete_nucleaire.ingestion.chunking import Chunk


def _make_chunk(i: int) -> Chunk:
    return Chunk(
        chunk_id=f"doc::p1::c{i}",
        doc_id="doc",
        doc_title="Doc",
        page=1,
        text="contenu",
    )


@pytest.fixture
def mock_pipeline():
    with patch("assistant_surete_nucleaire.api.main.get_retriever") as retriever, \
         patch("assistant_surete_nucleaire.api.main.get_generator") as generator, \
         patch("assistant_surete_nucleaire.api.main.get_checker") as checker, \
         patch("assistant_surete_nucleaire.api.main.get_rewriter") as rewriter:
        retriever.return_value = MagicMock()
        retriever.return_value.retrieve.return_value = []
        generator.return_value = MagicMock()
        generator.return_value.generate.return_value = "réponse générée"
        checker.return_value = MagicMock()
        checker.return_value.check.return_value = {"faithfulness_score": 0.9}
        rewriter.return_value = MagicMock()
        rewriter.return_value.rewrite.return_value = "question reformulée"
        yield retriever.return_value, generator.return_value, checker.return_value, rewriter.return_value


@pytest.mark.anyio
async def test_chat_fallback_when_no_chunks(mock_pipeline):
    retriever, generator, _, _ = mock_pipeline
    retriever.retrieve.return_value = []

    response = await chat(ChatRequest(question="q"))

    assert response.fallback_triggered is True
    assert response.sources == []
    generator.generate.assert_not_called()


@pytest.mark.anyio
async def test_chat_fallback_when_top_score_below_threshold(mock_pipeline):
    retriever, generator, _, _ = mock_pipeline
    below = config.confidence.min_rerank_score - 0.1
    retriever.retrieve.return_value = [(_make_chunk(0), below)]

    response = await chat(ChatRequest(question="q"))

    assert response.fallback_triggered is True
    generator.generate.assert_not_called()


@pytest.mark.anyio
async def test_chat_generates_when_top_score_above_threshold(mock_pipeline):
    retriever, generator, checker, _ = mock_pipeline
    above = config.confidence.min_rerank_score + 0.1
    retriever.retrieve.return_value = [(_make_chunk(0), above)]

    response = await chat(ChatRequest(question="q"))

    assert response.fallback_triggered is False
    assert response.answer == "réponse générée"
    generator.generate.assert_called_once()
    checker.check.assert_called_once()


@pytest.mark.anyio
async def test_chat_does_not_rewrite_without_history(mock_pipeline):
    retriever, _, _, rewriter = mock_pipeline
    retriever.retrieve.return_value = []

    response = await chat(ChatRequest(question="q"))

    rewriter.rewrite.assert_not_called()
    assert response.rewritten_question is None


@pytest.mark.anyio
async def test_chat_rewrites_with_history(mock_pipeline):
    retriever, _, _, rewriter = mock_pipeline
    retriever.retrieve.return_value = []
    history = [{"role": "user", "content": "précédente question"}]

    response = await chat(ChatRequest(question="q", history=history))

    rewriter.rewrite.assert_called_once()
    assert response.rewritten_question == "question reformulée"
