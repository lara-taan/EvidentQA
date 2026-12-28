"""Answer metrics, citation handling and S0, on small examples."""
import math

import pytest

from src.answering import ExtractiveAnswerer, cited_numbers, has_words, is_abstention, remove_citations
from src.metrics import abstention_scores, token_f1
from src.prompts import ABSTAIN, build_messages


def test_token_f1():
    assert token_f1("Paris", ["Paris"]) == 1.0
    # 5 words left after dropping "the": precision 1/5, recall 1/1 -> F1 = 1/3
    assert token_f1("The capital of France is Paris.", ["Paris"]) == pytest.approx(1 / 3)
    assert token_f1("Lyon", ["Paris", "Lyon"]) == 1.0
    assert token_f1("Lyon", ["Paris"]) == 0.0


def test_abstention_scores():
    # refused: one unanswerable (right) and one answerable (wrong); one unanswerable missed
    s = abstention_scores([True, True, False, False], [False, True, False, True])
    assert s == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "wrong_refusal_rate": 0.5}
    never = abstention_scores([False, False], [False, True])
    assert math.isnan(never["precision"]) and never["recall"] == never["f1"] == 0


def test_citations():
    assert remove_citations("It is Paris [1]. Yes [2, 3].") == "It is Paris. Yes."
    assert cited_numbers("It is Paris [1]. Yes [2, 3].") == [1, 2, 3]
    assert cited_numbers("In 1990 it ended.") == []
    assert not has_words("[1] [1]") and has_words("[1] 1939")
    assert not has_words("Passage 1") and not has_words("[Passage 2]")
    assert cited_numbers("Yes [Passage 2].") == [2] and remove_citations("Yes [Passage 2].") == "Yes."


def test_abstention_detection():
    assert is_abstention(ABSTAIN) and is_abstention(f"{ABSTAIN} [1]")
    assert is_abstention("Insufficient evidence.")
    assert is_abstention("The passage does not contain the answer to this question.")
    assert not is_abstention("The treaty does not mention slavery.")
    assert not is_abstention("People with experience do not need to do anything.")


def test_prompts():
    messages = build_messages("Who?", ["first text", "second text"], "rules")
    assert "Passage 1: first text" in messages[-1]["content"]
    assert "Passage 2: second text" in messages[-1]["content"]
    assert messages[-1]["content"].endswith("Question: Who?")
    with_examples = build_messages("Who?", ["first text", "second text"], "examples")
    assert [m["role"] for m in with_examples] == ["system"] + ["user", "assistant"] * 2 + ["user"]
    assert with_examples[-1] == messages[-1]
    assert "passage" not in build_messages("Who?", [], None)[0]["content"].lower()


def test_extractive_copies_the_closest_sentence():
    passages = ["Cats sleep a lot. Dogs bark.", "The tower is in Paris. It is tall."]
    answer = ExtractiveAnswerer(passages).answer("Where is the tower?", passages)
    assert answer == "The tower is in Paris. [2]"
