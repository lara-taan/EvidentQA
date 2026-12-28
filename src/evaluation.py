"""Turns retrieved passages and generated answers into tables of scores."""
import time

import numpy as np
import pandas as pd

from src.answering import has_words, remove_citations
from src.metrics import (abstention_scores, cluster_bootstrap_ci, contains_answer, gold_rank,
                         recall_at_k, reciprocal_rank, token_f1)


def per_question_metrics(retrieved: list[list[str]], questions: pd.DataFrame,
                         text_by_id: dict, k_values: list[int], cutoff: int) -> dict:
    """One value per question for every metric. `retrieved` holds passage IDs, best first."""
    ranks = [gold_rank(r, gold) for r, gold in zip(retrieved, questions["gold_passage_id"])]
    metrics = {f"Recall@{k}": recall_at_k(ranks, k) for k in k_values}
    metrics[f"MRR@{cutoff}"] = reciprocal_rank(ranks, cutoff)
    # Secondary: is an accepted answer string anywhere in the top 5, gold passage or not?
    metrics["AnswerInTop5"] = np.array([
        float(any(contains_answer(text_by_id[p], answers) for p in r[:5]))
        for r, answers in zip(retrieved, questions["answers"])])
    return metrics


def mean_rows(name: str, metrics: dict, articles, boot: dict, seed: int) -> list[dict]:
    """Average of each metric with its confidence interval (whole articles resampled)."""
    rows = []
    for metric, values in metrics.items():
        low, high = cluster_bootstrap_ci(values, articles, boot["n_resamples"],
                                         boot["confidence"], seed)
        rows.append({"system": name, "metric": metric, "value": values.mean(),
                     "ci_low": low, "ci_high": high, "questions": len(values)})
    return rows


def difference_rows(a: str, b: str, scores: dict, articles, boot: dict, seed: int) -> list[dict]:
    """Paired comparison a - b: both systems answer the same questions, so subtract per question."""
    differences = {metric: scores[a][metric] - scores[b][metric] for metric in scores[a]}
    return mean_rows(f"{a} minus {b}", differences, articles, boot, seed)


def milliseconds_per_query(retriever, questions, k: int) -> np.ndarray:
    """Time questions one at a time, as a real user would send them."""
    times = []
    for question in questions:
        start = time.perf_counter()
        retriever.search(question, k)
        times.append(1000 * (time.perf_counter() - start))
    return np.array(times)


def judge_answers(records: pd.DataFrame, questions: pd.DataFrame) -> pd.DataFrame:
    """Add correctness columns to generated answers (one row per system and question).

    has_gold: an accepted answer string appears in the output (False when it abstained)
    token_f1: word overlap with the gold answer (0 when it abstained)
    Both only make sense for answerable questions, and are left empty for the others.
    """
    merged = records.merge(questions[["question_id", "title", "question", "answers", "answerable"]],
                           on="question_id", validate="many_to_one")
    clean = merged["output"].map(remove_citations)
    judged = merged["answerable"]
    replied = ~merged["abstained"]
    merged["has_gold"] = [float(r and contains_answer(t, a)) if ok else np.nan
                          for t, a, r, ok in zip(clean, merged["answers"], replied, judged)]
    merged["token_f1"] = [(token_f1(t, a) if r else 0.0) if ok else np.nan
                          for t, a, r, ok in zip(clean, merged["answers"], replied, judged)]
    return merged


def answer_summary(judged: pd.DataFrame) -> dict:
    """Averages for one system."""
    scores = abstention_scores(judged["abstained"], judged["answerable"])
    has_gold = judged["has_gold"].mean()
    replies = judged[~judged["abstained"]]
    # A citation is valid if it names a passage that was really shown.
    cited = [any(1 <= n <= len(shown) for n in numbers)
             for numbers, shown in zip(replies["cited"], replies["passage_ids"])]
    return {
        "answerable": int(judged["answerable"].sum()), "unanswerable": int((~judged["answerable"]).sum()),
        "has_gold": has_gold, "token_f1": judged["token_f1"].mean(),
        **{f"abstention_{k}" if k != "wrong_refusal_rate" else k: v for k, v in scores.items()},
        # Used to choose settings. Both question types weigh the same, so a system cannot win
        # by always answering (recall 0) or by always refusing (has_gold 0).
        "balanced_score": (has_gold + scores["recall"]) / 2,
        "valid_citation_rate": np.mean(cited) if cited else np.nan,
        # Should be 0. A high value means the prompt is broken, not that the model knows little.
        "wordless_rate": np.mean([not has_words(t) for t in judged["output"]]),
        "median_seconds": judged["generation_seconds"].median(),
    }
