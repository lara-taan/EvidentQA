"""Faithfulness logic with a fake NLI model."""
import numpy as np
import pytest

from src.faithfulness import (FaithfulnessScorer, build_premises, choose_threshold, cohen_kappa,
                              sentence_windows, supported_share)


def test_windows():
    assert sentence_windows("A. B. C. D.", 3) == ["A. B. C.", "B. C. D."]
    assert sentence_windows("A. B.", 3) == ["A. B."]


def test_premises_combine_sizes_without_repeats():
    assert build_premises(["A. B. C.", "D."], [1, 2]) == ["A.", "B.", "C.", "A. B.", "B. C.", "D."]


def test_supported_share():
    assert supported_share([0.9, 0.2], 0.5) == 0.5
    assert supported_share([0.5], 0.5) == 1.0


def make_scorer():
    class FakeNLI:
        """Entailment is likely only if the premise contains the hypothesis."""
        def predict(self, pairs, apply_softmax, show_progress_bar):
            return np.array([[0, 5, 0] if h in p else [0, 0, 5] for p, h in pairs])

    scorer = FaithfulnessScorer.__new__(FaithfulnessScorer)      # skip loading a real model
    scorer.model, scorer.window_sizes, scorer.entailment = FakeNLI(), [1], 1
    return scorer


def test_each_sentence_takes_its_best_premise():
    result = make_scorer().entailments("Dogs bark. [1] Cats fly. [2]", ["Cats sleep. Dogs bark.", "Fish swim."])
    assert [r["sentence"] for r in result] == ["Dogs bark.", "Cats fly."]
    assert result[0]["entailment"] > 0.9 and result[0]["premise"] == "Dogs bark."
    assert result[1]["entailment"] < 0.1


def test_no_evidence_gives_no_score():
    assert make_scorer().entailments("Dogs bark.", []) == []


def test_choose_threshold():
    result = choose_threshold([0.1, 0.2, 0.8, 0.9], [False, False, True, True])
    assert result == {"threshold": pytest.approx(0.5), "balanced_accuracy": 1.0}
    with pytest.raises(ValueError):
        choose_threshold([0.1, 0.9], [True, True])


def test_cohen_kappa():
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    # agree on 2 of 4 with half "yes" each: exactly what chance gives
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
