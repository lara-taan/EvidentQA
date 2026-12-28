"""Stage 2: explore the data. Two questions matter for later design choices:

  1. How many passages are too long for the embedding model (256 tokens)?
  2. How many words do questions share with their gold passage? (High sharing helps BM25.)

Questions are explored on DEV only. Passage lengths use the whole corpus, because every
passage is indexed; this involves no question or label.

Run:  python scripts/02_explore_data.py
Writes results/exploration.json and two figures.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from transformers import AutoTokenizer

from src.config import RESULTS, load_config
from src.data import load_passages, load_questions
from src.plots import BLUE, INK, ORANGE, plt, save
from src.retrieval import make_tokenizer

cfg = load_config()
passages, dev = load_passages(), load_questions("dev")
model = cfg["embedding_model"]
limit = model["max_tokens"]


def summarize(values) -> dict:
    values = np.asarray(values)
    return {"min": int(values.min()), "median": float(np.median(values)),
            "mean": round(float(values.mean()), 1),
            "p95": round(float(np.percentile(values, 95)), 1), "max": int(values.max())}


# 1. Length in the embedding model's own tokens, counting its 2 special tokens.
# verbose=False hides a warning about long texts: finding those is the point here.
hf_tokenizer = AutoTokenizer.from_pretrained(model["hf_id"], revision=model["revision"])


def token_lengths(texts) -> np.ndarray:
    return np.array([len(ids) for ids in
                     hf_tokenizer(list(texts), truncation=False, verbose=False)["input_ids"]])


passage_lengths = token_lengths(passages["text"])
too_long = passage_lengths > limit

# 2. Share of a question's distinct words (stopwords removed, stemmed) found in a passage:
# its gold passage, compared with a random other passage of the SAME article.
tokenize = make_tokenizer(lowercase=True, stopwords=True, stem_words=True)
passage_words = {p.passage_id: set(tokenize(p.text)) for p in passages.itertuples()}
by_article = passages.groupby("title")["passage_id"].apply(list)
rng = np.random.default_rng(cfg["seed"])
gold_overlap, other_overlap = [], []
for q in dev[dev["answerable"]].itertuples():
    words = set(tokenize(q.question))
    if not words:
        continue
    other = rng.choice([p for p in by_article[q.title] if p != q.gold_passage_id])
    gold_overlap.append(len(words & passage_words[q.gold_passage_id]) / len(words))
    other_overlap.append(len(words & passage_words[other]) / len(words))

report = {
    "passage_tokens": summarize(passage_lengths),
    "passages_over_limit": {"limit": limit, "count": int(too_long.sum()),
                            "percent": round(100 * float(too_long.mean()), 1)},
    "dev_question_tokens": summarize(token_lengths(dev["question"])),
    "dev_answer_words": summarize([len(a[0].split()) for a in dev.loc[dev["answerable"], "answers"]]),
    "dev_question_word_overlap": {
        "questions": len(gold_overlap),
        "gold_passage_mean": round(float(np.mean(gold_overlap)), 3),
        "random_same_article_passage_mean": round(float(np.mean(other_overlap)), 3),
    },
    "example_dev_questions": {
        "answerable": dev[dev["answerable"]].sample(3, random_state=cfg["seed"])["question"].tolist(),
        "unanswerable": dev[~dev["answerable"]].sample(3, random_state=cfg["seed"])["question"].tolist(),
    },
}
(RESULTS / "exploration.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(passage_lengths, bins=range(0, int(passage_lengths.max()) + 25, 25),
        color=BLUE, edgecolor="white", linewidth=1)
ax.axvline(limit, color=INK, linewidth=1, linestyle="--")
ax.text(limit + 8, ax.get_ylim()[1] * 0.92,
        f"{limit}-token limit: {too_long.sum()} passages ({100 * too_long.mean():.1f}%) are longer")
ax.set(title="Most passages fit in the embedding model, some do not",
       xlabel="Passage length (MiniLM tokens)", ylabel="Passages")
save(fig, "passage_lengths.png")

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist([gold_overlap, other_overlap], bins=np.linspace(0, 1, 11), color=[BLUE, ORANGE],
        label=["Gold passage", "Random passage, same article"], edgecolor="white", linewidth=1)
ax.set(title="Questions share many words with their gold passage (dev)",
       xlabel="Share of question words found in the passage", ylabel="Questions")
ax.legend(loc="upper left", bbox_to_anchor=(0.28, 1))
save(fig, "question_overlap.png")
