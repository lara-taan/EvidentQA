"""The demo's logic, tested with stand-ins instead of the real models."""
import pandas as pd

from app import plain, respond

PASSAGES = pd.DataFrame({"passage_id": ["p0", "p1"], "title": ["A", "B"],
                         "text": ["The bridge opened in 1932.", "Unrelated text."]})


class Fake:
    """Plays retriever, generator and scorer, and records which ones were used."""

    def __init__(self, hits, answer="The bridge opened in 1932. [1]", entailment=0.9):
        self.hits, self.output, self.entailment, self.used = hits, answer, entailment, []

    def search(self, question, k):
        return self.hits

    def generate(self, messages):
        self.used.append("generator")
        self.prompt = messages[-1]["content"]
        return {"text": self.output}

    def entailments(self, answer, passages):
        self.used.append("scorer")
        return [{"sentence": answer, "entailment": self.entailment, "premise": passages[0]}]


def ask(fake):
    return respond("When did it open?", fake, fake, fake, PASSAGES, 1, "examples", 0.5)


def test_answer_is_scored_and_uses_only_the_top_passage():
    fake = Fake([(0, 2.0), (1, 1.0)])
    result = ask(fake)
    assert result["status"] == "answered" and result["faithfulness"] == 1.0
    assert result["cited"] == [1] and len(result["hits"]) == 2
    assert "Unrelated text." not in fake.prompt


def test_refusal_gets_no_faithfulness_score():
    fake = Fake([(0, 2.0)], answer="INSUFFICIENT_EVIDENCE")
    result = ask(fake)
    assert result["status"] == "refused" and "faithfulness" not in result
    assert fake.used == ["generator"]


def test_no_passage_found_never_reaches_the_generator():
    fake = Fake([])
    assert ask(fake)["status"] == "nothing found" and fake.used == []


def test_citation_of_a_passage_that_was_not_shown_is_ignored():
    assert ask(Fake([(0, 2.0)], answer="It opened in 1932. [2]"))["cited"] == []


def test_markdown_in_passages_is_escaped():
    assert plain("$5 *now*") == "\\$5 \\*now\\*"
