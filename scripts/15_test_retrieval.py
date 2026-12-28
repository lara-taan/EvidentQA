"""Stage 15: score R0-R4 on ALL answerable TEST questions.

Slow because of the reranker (about 2 seconds per question), but resumable.

Run:  python scripts/15_test_retrieval.py            (2 to 3 hours)
      python scripts/15_test_retrieval.py --quick    (rehearsal on a few dev questions)
Writes retrieval_test.csv, _per_question.csv, _by_overlap.csv and _latency.csv
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.data import load_dev_sample, load_passages, load_questions
from src.evaluation import (difference_rows, mean_rows, milliseconds_per_query,
                            per_question_metrics)
from src.final_run import start
from src.metrics import gold_rank
from src.neural import Embedder
from src.systems import CACHE, build_all, tokenizer_from

cfg, quick, split, out = start()
rcfg, boot, seed = cfg["retrieval"], cfg["bootstrap"], cfg["seed"]
CANDIDATES, MRR = rcfg["rerank_candidates"], f"MRR@{rcfg['mrr_cutoff']}"
passages = load_passages()
texts, ids = passages["text"].tolist(), passages["passage_id"].tolist()
text_by_id = dict(zip(ids, texts))
if quick:
    questions = load_dev_sample(cfg).head(cfg["final"]["quick_retrieval_questions"])
else:
    questions = load_questions(split)
    questions = questions[questions["answerable"]].reset_index(drop=True)
asked = questions["question"].tolist()

embedder = Embedder(cfg["embedding_model"], CACHE)
systems = build_all(cfg, texts, embedder)
begin = time.time()
for n, question in enumerate(asked, start=1):                # fills the reranker's saved scores
    systems["R4"].search(question, 10)
    if n % 100 == 0:
        print(f"R4: {n}/{len(asked)}, {time.time() - begin:.0f} s", flush=True)

# --- 1. Scores and paired differences ----------------------------------------------------
rows, scores, ranks = [], {}, {}
for name, retriever in systems.items():
    lists = [[ids[i] for i, _ in hits] for hits in retriever.search_many(asked, CANDIDATES)]
    scores[name] = per_question_metrics(lists, questions, text_by_id, rcfg["k_values"], rcfg["mrr_cutoff"])
    ranks[f"{name}_rank"] = [gold_rank(r, g) for r, g in zip(lists, questions["gold_passage_id"])]
    rows += mean_rows(name, scores[name], questions["title"], boot, seed)
# R4 minus R1 is the main comparison: best retriever on dev against BM25.
for a, b in [("R4", "R1"), ("R2", "R1"), ("R3", "R1"), ("R4", "R3"), ("R1", "R0")]:
    rows += difference_rows(a, b, scores, questions["title"], boot, seed)
table = pd.DataFrame(rows).round(4)
table.to_csv(out / "retrieval_test.csv", index=False)

# --- 2. By share of question words found in the gold passage -----------------------------
tokenize = tokenizer_from(cfg, "lowercase_stop_stem")
passage_words = {i: set(tokenize(t)) for i, t in text_by_id.items()}
overlap = [len(w & passage_words[g]) / max(len(w), 1) for w, g in
           zip((set(tokenize(q)) for q in asked), questions["gold_passage_id"])]
per_question = pd.concat([questions[["question_id", "title", "question", "gold_passage_id"]],
                          pd.DataFrame(ranks)], axis=1)
per_question["word_overlap"] = np.round(overlap, 3)
per_question.to_csv(out / "retrieval_test_per_question.csv", index=False)
bands = ["low (up to 50%)", "medium (50-75%)", "high (over 75%)"]
band = pd.Series(pd.cut(overlap, [-0.01, 0.5, 0.75, 1.0], labels=bands))
by_overlap = pd.DataFrame({n: s[MRR] for n, s in scores.items()}).groupby(band, observed=False).mean().round(4)
by_overlap.insert(0, "questions", band.value_counts().reindex(bands).to_numpy())
by_overlap.to_csv(out / "retrieval_test_by_overlap.csv", index_label="word_overlap")

# --- 3. Real time per question: no caches, one question at a time ------------------------
live = build_all(cfg, texts, embedder, use_rerank_cache=False)
embedder.cache_file = None
latency = []
timed = asked[:3 if quick else rcfg["latency_questions"]]
for name, retriever in live.items():
    retriever.search(timed[0], 10)                           # warm-up, not counted
    times = milliseconds_per_query(retriever, timed, 10)
    latency.append({"system": name, "median_ms": np.median(times),
                    "p95_ms": np.percentile(times, 95), "questions": len(times)})
pd.DataFrame(latency).round(2).to_csv(out / "retrieval_test_latency.csv", index=False)
print(table[table["metric"].isin(["Recall@1", "Recall@5", MRR])].to_string(index=False))
print(by_overlap.to_string(), "\n", pd.DataFrame(latency).round(1).to_string(index=False))
