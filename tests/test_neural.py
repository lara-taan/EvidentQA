"""Dense, fusion and reranking logic, with small fakes instead of real models."""
import json

import numpy as np
import pytest

from src.neural import DenseRetriever, HybridRetriever, RerankRetriever, reciprocal_rank_fusion


class FakeEmbedder:
    vectors = {"north": [0, 1], "east": [1, 0], "northeast": [0.6, 0.8]}

    def encode(self, texts):
        return np.array([self.vectors[t] for t in texts], dtype=float)


class FixedRanking:
    """Always returns the same passages, best first."""
    def __init__(self, order):
        self.order = order

    def search_many(self, questions, k):
        return [[(i, 1.0) for i in self.order[:k]] for _ in questions]


def test_dense_passage_scores_as_its_best_chunk():
    # Passage 0 has two chunks (east, north); passage 1 has one (northeast).
    dense = DenseRetriever(["east", "north", "northeast"], [0, 0, 1], FakeEmbedder())
    assert dense.search("north", 5) == [(0, 1.0), (1, pytest.approx(0.8))]


def test_rrf_matches_hand_calculation():
    fused = reciprocal_rank_fusion([[7, 8], [8, 9]], constant=60)
    assert fused[0] == (8, pytest.approx(1 / 62 + 1 / 61))      # in both lists, so it wins
    assert [item for item, _ in fused] == [8, 7, 9]


def test_hybrid_only_uses_the_requested_depth():
    hybrid = HybridRetriever(FixedRanking([1, 2, 3]), FixedRanking([1, 4, 5]), 60, depth=2)
    assert {i for i, _ in hybrid.search("q", 10)} == {1, 2, 4}


def test_reranker_reorders_candidates_and_resumes_from_cache(tmp_path):
    class FakeModel:
        calls = 0

        def predict(self, pairs, show_progress_bar):
            FakeModel.calls += 1
            return [float(text) for _, text in pairs]          # score = number in the text

    def make():
        r = RerankRetriever.__new__(RerankRetriever)           # skip loading a real model
        r.base, r.texts, r.candidates = FixedRanking([0, 1, 2, 3]), ["1", "5", "3", "9"], 3
        r.model, r.cache_file, r.cached = FakeModel(), tmp_path / "scores.jsonl", {}
        return r

    first = make()
    # Passage 3 has the best score but is outside the 3 candidates, so it cannot appear.
    assert [i for i, _ in first.search("q", 10)] == [1, 2, 0]
    first.search("q", 10)
    assert FakeModel.calls == 1
    assert json.loads(first.cache_file.read_text())["question"] == "q"
