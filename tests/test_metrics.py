"""Metrics checked against small examples worked out by hand."""
import numpy as np
import pytest

from src.metrics import (cluster_bootstrap_ci, contains_answer, gold_rank,
                         normalize_answer, recall_at_k, reciprocal_rank)

INF = float("inf")


def test_gold_rank():
    assert gold_rank(["p1", "p2", "p3"], "p1") == 1
    assert gold_rank(["p1", "p2", "p3"], "p3") == 3
    assert gold_rank(["p1", "p2", "p3"], "p9") == INF
    assert gold_rank([], "p1") == INF


def test_recall_at_k():
    ranks = [1, 3, 11, INF]
    assert recall_at_k(ranks, 1).mean() == 0.25     # only the first question
    assert recall_at_k(ranks, 3).mean() == 0.5
    assert recall_at_k(ranks, 10).mean() == 0.5


def test_mrr():
    # (1/1 + 1/2 + 0 + 0) / 4 : rank 11 is beyond the cutoff
    assert reciprocal_rank([1, 2, 11, INF], 10).mean() == pytest.approx(0.375)


def test_answer_matching():
    assert normalize_answer("The  Eiffel-Tower!") == "eiffeltower"
    assert contains_answer("It was built in the 10th century.", ["10th century"])
    assert contains_answer("Made in France.", ["Spain", "France"])
    assert not contains_answer("A big party", ["art"])
    assert not contains_answer("anything", ["the"])  # empty after normalisation


def test_bootstrap_is_repeatable_and_contains_mean():
    values, clusters = [1, 1, 0, 1, 0, 0], ["a", "a", "b", "b", "c", "c"]
    first = cluster_bootstrap_ci(values, clusters, 2000, 0.95, seed=1)
    assert first == cluster_bootstrap_ci(values, clusters, 2000, 0.95, seed=1)
    assert first[0] <= np.mean(values) <= first[1]


def test_bootstrap_resamples_articles_not_questions():
    # Two articles, one all right and one all wrong: whole-article draws give 0, 0.5 or 1,
    # so the interval must be [0, 1]. Resampling 200 questions would give about [0.43, 0.57].
    values = [1] * 100 + [0] * 100
    clusters = ["a"] * 100 + ["b"] * 100
    assert cluster_bootstrap_ci(values, clusters, 2000, 0.95, seed=0) == (0.0, 1.0)
