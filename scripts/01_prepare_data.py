"""Stage 1: build the passage corpus and the dev/test questions, then check for leakage.

Run from the project folder:  python scripts/01_prepare_data.py
Writes data/processed/*.jsonl and results/data_summary.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import RESULTS, load_config
from src.data import (build_passages, build_questions, drop_cross_split_repeats,
                      load_raw, question_key, save_processed, split_articles)

cfg = load_config()
raw = load_raw(cfg["dataset"])
passages = build_passages(raw)
questions, cleaning = build_questions(raw, passages)

article_split = split_articles(raw["title"], cfg["dataset"]["dev_article_fraction"], cfg["seed"])
passages["split"] = passages["title"].map(article_split)
questions["split"] = questions["title"].map(article_split)
questions, dropped = drop_cross_split_repeats(questions)
cleaning["dev_questions_dropped_repeated_in_test"] = dropped

# --- Leakage checks: stop here if any of them fails -------------------------------------
dev, test = (questions[questions["split"] == s] for s in ("dev", "test"))
assert not set(dev["title"]) & set(test["title"]), "an article is in both splits"
assert not set(dev["gold_passage_id"]) & set(test["gold_passage_id"]), "a passage is in both splits"
assert not set(dev["question"].map(question_key)) & set(test["question"].map(question_key)), \
    "a question is in both splits"
assert passages["text"].is_unique and questions["question_id"].is_unique
assert raw.groupby("context")["title"].nunique().max() == 1, "a paragraph belongs to two articles"

# Exact matching misses paragraphs that are almost the same, so also measure the highest
# word similarity (1 = same words) between any dev passage and any test passage.
tfidf = TfidfVectorizer().fit_transform(passages["text"])
is_dev = (passages["split"] == "dev").to_numpy()
closest = (tfidf[is_dev] @ tfidf[~is_dev].T).max()

save_processed(passages, questions)


def describe(split: str) -> dict:
    q, p = questions[questions["split"] == split], passages[passages["split"] == split]
    return {
        "articles": int(p["title"].nunique()), "passages": len(p), "questions": len(q),
        "answerable": int(q["answerable"].sum()), "unanswerable": int((~q["answerable"]).sum()),
        "article_titles": sorted(p["title"].unique()),
    }


summary = {
    "dataset": cfg["dataset"], "seed": cfg["seed"],
    "raw_questions": len(raw), "unique_passages": len(passages),
    "cleaning": cleaning, "questions_after_cleaning": len(questions),
    "splits": {s: describe(s) for s in ("dev", "test")},
    "leakage_checks": {
        "shared_articles": 0, "shared_passages": 0, "shared_questions": 0,  # asserted above
        "highest_dev_test_passage_similarity": round(float(closest), 3),
    },
}
RESULTS.mkdir(exist_ok=True)
(RESULTS / "data_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
