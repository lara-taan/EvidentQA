"""Faithfulness: is an answer supported by the passages the generator was shown?

Method: an NLI model (natural language inference) reads a premise and a hypothesis, and
returns the probability that the premise ENTAILS the hypothesis, i.e. proves it.
  premise    = a few neighbouring sentences from one passage
  hypothesis = one sentence of the answer, without its citation marks
A sentence scores as its best-supporting premise. An answer's score is the share of its
sentences whose entailment reaches the threshold.

This measures support by the evidence, NOT truth: an answer can be faithful to a wrong
passage, or correct but unsupported.
"""
import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder

from src.answering import remove_citations
from src.chunking import split_sentences


def sentence_windows(text: str, size: int) -> list[str]:
    """Every run of `size` neighbouring sentences (or the whole text if it is shorter)."""
    sentences = split_sentences(text)
    return [" ".join(sentences[i:i + size]) for i in range(max(1, len(sentences) - size + 1))]


def build_premises(passages: list[str], window_sizes: list[int]) -> list[str]:
    """All windows of all sizes, without repeats.

    Single sentences matter most: this small NLI model often misses a fact that sits inside
    a longer premise. Longer windows are kept for answers that need two sentences together,
    for example when "he" refers to a name in the sentence before.
    """
    return list(dict.fromkeys(w for text in passages for size in window_sizes
                              for w in sentence_windows(text, size)))


def supported_share(entailments: list[float], threshold: float) -> float:
    """Answer score: fraction of its sentences that are supported."""
    return float(np.mean([e >= threshold for e in entailments]))


class FaithfulnessScorer:
    def __init__(self, model_cfg: dict, window_sizes: list[int]):
        self.model = CrossEncoder(model_cfg["hf_id"], revision=model_cfg["revision"],
                                  device="cpu", max_length=512)
        self.window_sizes = window_sizes
        # Read the label order from the model itself; a wrong order would silently
        # measure contradiction instead of support.
        labels = {name.lower(): i for i, name in self.model.config.id2label.items()}
        self.entailment = labels["entailment"]

    def entailments(self, answer: str, passages: list[str]) -> list[dict]:
        """For each answer sentence: its best entailment probability and the premise behind it."""
        premises = build_premises(passages, self.window_sizes)
        sentences = [s for s in split_sentences(remove_citations(answer)) if s.strip()]
        if not premises or not sentences:
            return []
        pairs = [(premise, sentence) for sentence in sentences for premise in premises]
        logits = np.asarray(self.model.predict(pairs, apply_softmax=False, show_progress_bar=False),
                            dtype=float)
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))         # softmax
        probability = (exp / exp.sum(axis=1, keepdims=True))[:, self.entailment]
        table = probability.reshape(len(sentences), len(premises))
        return [{"sentence": s, "entailment": float(row.max()), "premise": premises[int(row.argmax())]}
                for s, row in zip(sentences, table)]


def score_answers(scorer: FaithfulnessScorer, answers: pd.DataFrame, text_by_id: dict,
                  threshold: float) -> pd.DataFrame:
    """Add faithfulness columns to answers that have passages and are not refusals.

    An answer without any words has no sentence to check, and counts as not supported.
    """
    details = [scorer.entailments(a.output, [text_by_id[p] for p in a.passage_ids])
               for a in answers.itertuples()]
    scored = answers.copy()
    scored["min_entailment"] = [min((d["entailment"] for d in ds), default=0.0) for ds in details]
    scored["faithfulness"] = [supported_share([d["entailment"] for d in ds], threshold) if ds else 0.0
                              for ds in details]
    scored["best_premise"] = [ds[0]["premise"] if ds else "" for ds in details]
    scored["fully_supported"] = scored["faithfulness"] == 1.0
    return scored


def choose_threshold(scores, supported) -> dict:
    """Pick the entailment threshold that best matches human labels.

    Uses balanced accuracy (mean of the hit rates on supported and unsupported answers), so
    the larger group cannot decide alone. Candidates lie halfway between neighbouring scores;
    when several are equally good, the middle one is taken.
    """
    scores, supported = np.asarray(scores, dtype=float), np.asarray(supported, dtype=bool)
    if supported.all() or not supported.any():
        raise ValueError("labels must include both supported and not-supported answers")
    values = np.unique(np.concatenate([[0.0], scores, [1.0]]))
    candidates = (values[:-1] + values[1:]) / 2
    accuracy = np.array([((scores >= t)[supported].mean() + (scores < t)[~supported].mean()) / 2
                         for t in candidates])
    top = candidates[accuracy == accuracy.max()]
    return {"threshold": float(top[len(top) // 2]), "balanced_accuracy": float(accuracy.max())}


def cohen_kappa(a, b) -> float:
    """Agreement between two yes/no raters beyond chance: 1 = perfect, 0 = chance level."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    observed = (a == b).mean()
    by_chance = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((observed - by_chance) / (1 - by_chance)) if by_chance < 1 else float("nan")
