"""Dataset loading, cleaning and splitting.

DATASET
  Name:     SQuAD 2.0, official VALIDATION split only
  URL:      https://huggingface.co/datasets/rajpurkar/squad_v2
  Language: English (Wikipedia paragraphs)
  Task:     extractive question answering, including unanswerable questions
  Records:  11,873 questions
  Labels:   answer strings; an empty list means "unanswerable from this paragraph"
  Licence:  CC BY-SA 4.0

The paragraph a question was written from is used as its GOLD PASSAGE for retrieval.
"""
import random
import re

import pandas as pd
from huggingface_hub import hf_hub_download

from src.config import PROCESSED


def load_raw(dataset_cfg: dict) -> pd.DataFrame:
    """Download (once, then cached) the validation file at a fixed version."""
    path = hf_hub_download(
        dataset_cfg["hf_id"], dataset_cfg["file"],
        repo_type="dataset", revision=dataset_cfg["revision"],
    )
    return pd.read_parquet(path)


def clean_whitespace(text: str) -> str:
    return " ".join(text.split())


def question_key(question: str) -> str:
    """Form used to spot repeated questions: ignores case, punctuation and spacing."""
    return " ".join(re.findall(r"\w+", question.lower()))


def build_passages(raw: pd.DataFrame) -> pd.DataFrame:
    """One row per unique paragraph. IDs follow first appearance, so they are stable."""
    passages = pd.DataFrame({
        "title": raw["title"],
        "text": raw["context"].map(clean_whitespace),
    }).drop_duplicates("text").reset_index(drop=True)
    passages.insert(0, "passage_id", [f"p{i:04d}" for i in range(len(passages))])
    return passages


def build_questions(raw: pd.DataFrame, passages: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per question, linked to its gold passage. Also returns cleaning counts.

    When the same question is asked twice about the same paragraph:
      - labels agree    -> keep one copy and merge the accepted answers
      - labels disagree -> drop all copies (one says answerable, the other says not)
    """
    text_to_id = dict(zip(passages["text"], passages["passage_id"]))
    questions = pd.DataFrame({
        "question_id": raw["id"],
        "title": raw["title"],
        "question": raw["question"].map(clean_whitespace),
        "gold_passage_id": raw["context"].map(clean_whitespace).map(text_to_id),
        # dict.fromkeys removes repeated answers but keeps their order
        "answers": [list(dict.fromkeys(a["text"])) for a in raw["answers"]],
    })
    questions["answerable"] = questions["answers"].map(len) > 0

    kept, merged, conflicting = [], 0, 0
    keys = questions["question"].map(question_key)
    for _, group in questions.groupby([questions["gold_passage_id"], keys], sort=False):
        if group["answerable"].nunique() > 1:
            conflicting += len(group)
            continue
        row = group.iloc[0].to_dict()
        row["answers"] = list(dict.fromkeys(a for answers in group["answers"] for a in answers))
        merged += len(group) - 1
        kept.append(row)
    counts = {"repeated_questions_merged": merged, "conflicting_label_questions_dropped": conflicting}
    return pd.DataFrame(kept), counts


def split_articles(titles, dev_fraction: float, seed: int) -> dict:
    """Assign whole ARTICLES to dev or test, so related questions never sit in both."""
    titles = sorted(set(titles))          # sort first: the result depends only on the seed
    random.Random(seed).shuffle(titles)
    n_dev = round(len(titles) * dev_fraction)
    return {title: ("dev" if i < n_dev else "test") for i, title in enumerate(titles)}


def drop_cross_split_repeats(questions: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """If a question's wording appears in both splits, remove it from dev (test is untouched)."""
    keys = questions["question"].map(question_key)
    test_keys = set(keys[questions["split"] == "test"])
    repeated = (questions["split"] == "dev") & keys.isin(test_keys)
    return questions[~repeated].reset_index(drop=True), int(repeated.sum())


def save_processed(passages: pd.DataFrame, questions: pd.DataFrame) -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    passages.to_json(PROCESSED / "passages.jsonl", orient="records", lines=True, force_ascii=False)
    questions.to_json(PROCESSED / "questions.jsonl", orient="records", lines=True, force_ascii=False)


def load_passages() -> pd.DataFrame:
    return pd.read_json(PROCESSED / "passages.jsonl", lines=True)


def load_questions(split: str) -> pd.DataFrame:
    """Load one split. The caller must name it, so test is never loaded by accident."""
    if split not in ("dev", "test"):
        raise ValueError("split must be 'dev' or 'test'")
    questions = pd.read_json(PROCESSED / "questions.jsonl", lines=True)
    return questions[questions["split"] == split].reset_index(drop=True)


def load_dev_sample(cfg: dict) -> pd.DataFrame:
    """Fixed random sample of answerable dev questions, on which all of R0-R4 are compared."""
    dev = load_questions("dev")
    return dev[dev["answerable"]].sample(
        cfg["retrieval"]["rerank_dev_questions"], random_state=cfg["seed"]).reset_index(drop=True)


def load_answer_sample(split: str, sizes: dict, seed: int) -> pd.DataFrame:
    """Fixed random mix of answerable and unanswerable questions for the end-to-end systems."""
    questions = load_questions(split)
    parts = [questions[questions["answerable"] == flag].sample(sizes[name], random_state=seed)
             for flag, name in ((True, "answerable"), (False, "unanswerable"))]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
