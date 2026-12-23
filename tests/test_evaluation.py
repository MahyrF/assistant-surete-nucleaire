# tests/test_evaluation.py
"""Tests unitaires pour l'évaluation du pipeline RAG."""
import pytest

from assistant_surete_nucleaire.evaluation.evaluate import (
    check_refusal,
    compute_retrieval_metrics,
)


def test_compute_retrieval_metrics_perfect_match():
    """Un seul chunk attendu, retrouvé en rang 1 → hit=1, recall=1, mrr=1."""
    metrics = compute_retrieval_metrics(["a"], ["a"], k=10)
    assert metrics["hit_rate"] == 1
    assert metrics["recall"] == 1.0
    assert metrics["mrr"] == 1.0


def test_compute_retrieval_metrics_no_match():
    """Aucun chunk attendu retrouvé → hit=0, recall=0, mrr=0."""
    metrics = compute_retrieval_metrics(["x", "y"], ["a"], k=10)
    assert metrics["hit_rate"] == 0
    assert metrics["recall"] == 0.0
    assert metrics["mrr"] == 0.0


def test_compute_retrieval_metrics_partial_recall():
    """3 chunks attendus, 2 retrouvés en rangs 2 et 4 → recall=2/3, mrr=1/2."""
    metrics = compute_retrieval_metrics(["z", "a", "w", "b", "x"], ["a", "b", "c"], k=10)
    assert metrics["hit_rate"] == 1
    assert metrics["recall"] == pytest.approx(2 / 3)
    assert metrics["mrr"] == pytest.approx(0.5)


def test_compute_retrieval_metrics_empty_expected():
    """Aucun chunk attendu → None (cas hors périmètre)."""
    assert compute_retrieval_metrics(["a"], [], k=10) is None


def test_check_refusal_detects_prompt_generation_message():
    """Le message exact du prompt de génération doit être détecté comme refus."""
    answer = "Je ne trouve pas d'information sur ce sujet dans les documents fournis."
    assert check_refusal(answer) is True


def test_check_refusal_detects_api_fallback_message():
    """Le message de fallback de l'API doit être détecté comme refus."""
    answer = "Je ne dispose pas d'informations suffisamment fiables dans les documents fournis pour répondre à cette question."
    assert check_refusal(answer) is True


def test_check_refusal_returns_false_for_normal_answer():
    """Une réponse normale ne doit pas être détectée comme refus."""
    answer = "Un écart de conformité est défini comme un écart à une exigence définie d'un EIP."
    assert check_refusal(answer) is False
