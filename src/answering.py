"""The end-to-end systems S0-S4: retrieve passages, then answer from them.

  S0  BM25 passages, extractive: copies the sentence most similar to the question
  S1  no passages: the generator answers from memory (closed-book)
  S2  BM25 passages + generator
  S3  best retriever on dev (R4) + generator
  S4  gold passage + generator: an upper bound, for answerable questions only
"""
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.chunking import split_sentences
from src.generation import Generator
from src.prompts import build_messages

CITATION = re.compile(r"\s*\[\s*(?:passage\s+)?\d+(?:\s*,\s*\d+)*\s*\]", re.IGNORECASE)  # [1], [1, 2], [Passage 1]


def remove_citations(text: str) -> str:
    return CITATION.sub("", text).strip()


def has_words(text: str) -> bool:
    """False for an output that is only a citation, "[1]" or "Passage 1": it answers nothing."""
    rest = re.sub(r"\bpassage \d+", "", remove_citations(text), flags=re.IGNORECASE)
    return any(c.isalnum() for c in rest)


def cited_numbers(text: str) -> list[int]:
    """Passage numbers cited in an answer, in order: "Yes [2]. No [1, 3]." -> [2, 1, 3]"""
    return [int(n) for group in CITATION.findall(text) for n in re.findall(r"\d+", group)]


# The small model often refuses in its own words instead of the exact code word, for example
# "Insufficient evidence." or "The passage does not contain the answer to this question."
REFUSAL = re.compile(
    r"insufficient[ _]evidence"
    r"|^the (passages?|question)( \d+)? (do|does) not (contain|provide|mention|state)\b",
    re.IGNORECASE)


def is_abstention(text: str) -> bool:
    """True for the code word and for clear refusals in other words."""
    return bool(REFUSAL.search(text.strip()))


class ExtractiveAnswerer:
    """S0. No language model, so it can only copy a sentence, and it never abstains."""

    def __init__(self, texts: list[str]):
        self.vectorizer = TfidfVectorizer().fit(texts)

    def answer(self, question: str, passages: list[str]) -> str:
        candidates = [(sentence, number) for number, text in enumerate(passages, start=1)
                      for sentence in split_sentences(text)]
        sentences = self.vectorizer.transform([s for s, _ in candidates])
        similarity = (sentences @ self.vectorizer.transform([question]).T).toarray().ravel()
        sentence, number = candidates[int(np.argmax(similarity))]
        return f"{sentence} [{number}]"


class AnswerSystems:
    """Runs any of S0-S4 on one question."""

    def __init__(self, passage_ids: list[str], texts: list[str], retrievers: dict,
                 generator: Generator, best_retriever: str = "R4"):
        self.ids, self.texts = passage_ids, texts
        self.index = {p: i for i, p in enumerate(passage_ids)}
        self.retrievers, self.generator = retrievers, generator
        self.extractive = ExtractiveAnswerer(texts)
        self.retriever_of = {"S0": "R1", "S2": "R1", "S3": best_retriever}

    def passages_for(self, system: str, question: str, gold_id: str, k: int) -> list[int]:
        if system == "S1":
            return []
        if system == "S4":
            return [self.index[gold_id]]
        return [i for i, _ in self.retrievers[self.retriever_of[system]].search(question, k)]

    def run(self, system: str, question: str, gold_id: str, k: int, prompt: str) -> dict:
        shown = self.passages_for(system, question, gold_id, k)
        passages = [self.texts[i] for i in shown]
        if system == "S0":
            output, seconds = self.extractive.answer(question, passages), 0.0
        else:
            result = self.generator.generate(build_messages(question, passages, prompt))
            output, seconds = result["text"], result["seconds"]
        return {"system": system, "output": output, "abstained": is_abstention(output),
                "passage_ids": [self.ids[i] for i in shown], "cited": cited_numbers(output),
                "generation_seconds": seconds}
