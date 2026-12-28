"""Retrieval metrics and bootstrap confidence intervals.

Each question has exactly ONE gold passage. Recall@k is therefore 1 if that passage is
in the top k and 0 otherwise, and its average is simply the "hit rate".
"""
import re
import string
from collections import Counter

import numpy as np


def gold_rank(retrieved_ids: list[str], gold_id: str) -> float:
    """Position of the gold passage (1 = first), or infinity if it was not retrieved."""
    return retrieved_ids.index(gold_id) + 1 if gold_id in retrieved_ids else float("inf")


def recall_at_k(ranks, k: int) -> np.ndarray:
    """Per question: 1 if the gold passage is in the top k, else 0."""
    return (np.asarray(ranks, dtype=float) <= k).astype(float)


def reciprocal_rank(ranks, cutoff: int) -> np.ndarray:
    """Per question: 1/rank, or 0 beyond the cutoff. The average is MRR@cutoff."""
    ranks = np.asarray(ranks, dtype=float)
    return np.where(ranks <= cutoff, 1.0 / ranks, 0.0)


def normalize_answer(text: str) -> str:
    """Official SQuAD normalisation: lowercase, no punctuation, no articles, single spaces."""
    text = "".join(ch for ch in text.lower() if ch not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def contains_answer(text: str, answers: list[str]) -> bool:
    """True if any accepted answer appears in the text as whole words ("art" not in "party")."""
    padded = f" {normalize_answer(text)} "
    normalized = (normalize_answer(a) for a in answers)
    return any(f" {a} " in padded for a in normalized if a)


def cluster_bootstrap_ci(values, clusters, n_resamples: int, confidence: float, seed: int):
    """Confidence interval for a mean, resampling whole ARTICLES instead of questions.

    Questions from one article are related, so treating them as independent would give
    intervals that are too narrow. Each round draws as many articles as there are, with
    replacement, pools their questions and takes the mean. The interval is the middle
    `confidence` share of those means.

    For a PAIRED comparison, pass the per-question differences between two systems.
    """
    values = np.asarray(values, dtype=float)
    _, cluster_index = np.unique(np.asarray(clusters), return_inverse=True)
    sums = np.bincount(cluster_index, weights=values)
    sizes = np.bincount(cluster_index)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(sums), size=(n_resamples, len(sums)))
    means = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    tail = (1 - confidence) / 2
    low, high = np.quantile(means, [tail, 1 - tail])
    return float(low), float(high)


def token_f1(prediction: str, answers: list[str]) -> float:
    """SQuAD F1: word overlap between prediction and gold answer; best over accepted answers.

    Our systems write full sentences and gold answers are short spans, so precision (and F1)
    is low even for a perfect sentence. Exact match would be close to 0, so it is not used.
    """
    predicted, best = normalize_answer(prediction).split(), 0.0
    for answer in answers:
        gold = normalize_answer(answer).split()
        shared = sum((Counter(predicted) & Counter(gold)).values())
        if shared:
            precision, recall = shared / len(predicted), shared / len(gold)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


def abstention_scores(abstained, answerable) -> dict:
    """How well a system refuses. A refusal is right when the question is unanswerable."""
    abstained, answerable = np.asarray(abstained, dtype=bool), np.asarray(answerable, dtype=bool)
    right = int((abstained & ~answerable).sum())
    precision = right / abstained.sum() if abstained.any() else float("nan")
    recall = right / (~answerable).sum() if (~answerable).any() else float("nan")
    f1 = 2 * right / (abstained.sum() + (~answerable).sum()) if (~answerable).any() else float("nan")
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "wrong_refusal_rate": float(abstained[answerable].mean()) if answerable.any() else float("nan")}
