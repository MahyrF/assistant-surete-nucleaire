# tests/test_retrieval.py
"""Tests unitaires pour les retrievers (dense, hybride, reranked)."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from assistant_surete_nucleaire.config import config
from assistant_surete_nucleaire.ingestion.chunking import Chunk


@pytest.fixture
def fake_chunks():
    """Trois chunks factices pour tester la logique de retrieval."""
    return [
        Chunk(chunk_id="doc::p1::c0", doc_id="doc", doc_title="Doc", page=1, text="texte un"),
        Chunk(chunk_id="doc::p1::c1", doc_id="doc", doc_title="Doc", page=1, text="texte deux"),
        Chunk(chunk_id="doc::p1::c2", doc_id="doc", doc_title="Doc", page=1, text="texte trois"),
    ]


@pytest.fixture
def fake_embeddings():
    """Embeddings normalisés factices (3 chunks, dimension 4)."""
    rng = np.random.default_rng(42)
    emb = rng.normal(size=(3, 4))
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    return emb


def _make_dense_retriever(fake_chunks, fake_embeddings, query_emb):
    """Construit un DenseRetriever sans toucher au disque ni au modèle."""
    from assistant_surete_nucleaire.retrieval.dense_retriever import DenseRetriever

    with patch.object(DenseRetriever, "__init__", lambda self: None):
        retriever = DenseRetriever()
    retriever.chunks = fake_chunks
    retriever.embeddings = fake_embeddings
    retriever.model = MagicMock()
    retriever.model.encode.return_value = np.array([query_emb])
    return retriever


def test_dense_retriever_default_top_k_uses_config(fake_chunks, fake_embeddings):
    """Régression : top_k=None doit lire config.retrieval.top_k_dense (et non config.top_k_retrieval)."""
    query_emb = fake_embeddings[0]
    retriever = _make_dense_retriever(fake_chunks, fake_embeddings, query_emb)

    # Ne doit pas lever AttributeError
    results = retriever.retrieve("question", top_k=None)

    assert len(results) == min(config.retrieval.top_k_dense, len(fake_chunks))
    assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
    assert all(isinstance(r[0], Chunk) and isinstance(r[1], float) for r in results)


def test_dense_retriever_explicit_top_k(fake_chunks, fake_embeddings):
    """top_k explicite doit être respecté."""
    query_emb = fake_embeddings[1]
    retriever = _make_dense_retriever(fake_chunks, fake_embeddings, query_emb)

    results = retriever.retrieve("question", top_k=2)

    assert len(results) == 2


def test_dense_retriever_results_sorted_descending(fake_chunks, fake_embeddings):
    """Les résultats doivent être triés par score décroissant."""
    query_emb = fake_embeddings[0]
    retriever = _make_dense_retriever(fake_chunks, fake_embeddings, query_emb)

    results = retriever.retrieve("question", top_k=3)
    scores = [score for _, score in results]

    assert scores == sorted(scores, reverse=True)