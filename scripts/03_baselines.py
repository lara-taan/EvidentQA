"""Stage 3: tune and score the two lexical baselines, on DEV ONLY.

  R0 = TF-IDF + cosine similarity     R1 = BM25

Only answerable questions are used: unanswerable ones have no passage that answers them.
All passages (dev and test articles) are searched, so the task is as hard as it will be
in the final test. Settings are chosen by dev MRR@10.

Run:  python scripts/03_baselines.py
Writes results/baselines_dev*.csv, baselines_selected.json and one figure.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import RESULTS, load_config
from src.data import load_passages, load_questions
from src.evaluation import (difference_rows, mean_rows, milliseconds_per_query,
                            per_question_metrics)
from src.metrics import gold_rank, recall_at_k, reciprocal_rank
from src.plots import BLUE, ORANGE, plt, save
from src.retrieval import BM25Retriever, TfidfRetriever, make_tokenizer

cfg = load_config()
rcfg, boot = cfg["retrieval"], cfg["bootstrap"]
K_VALUES, CUTOFF = rcfg["k_values"], rcfg["mrr_cutoff"]
DEPTH = max(K_VALUES + [CUTOFF])            # how many passages to retrieve per question

passages, dev = load_passages(), load_questions("dev")
dev = dev[dev["answerable"]].reset_index(drop=True)
texts, ids = passages["text"].tolist(), passages["passage_id"].tolist()


def run(retriever) -> tuple[list, np.ndarray]:
    """Search all dev questions. Returns the retrieved IDs and the gold passage's ranks."""
    hits_per_question = retriever.search_many(dev["question"].tolist(), DEPTH)
    retrieved = [[ids[i] for i, _ in hits] for hits in hits_per_question]
    ranks = [gold_rank(r, g) for r, g in zip(retrieved, dev["gold_passage_id"])]
    return retrieved, np.array(ranks)


def mrr(ranks) -> float:
    return float(reciprocal_rank(ranks, CUTOFF).mean())


# --- 1. Choose the tokenization, separately for each method ------------------------------
tuning = []


def try_setting(method: str, stage: str, variant: str, retriever, **params) -> dict:
    _, ranks = run(retriever)
    row = {"method": method, "stage": stage, "tokenization": variant, **params,
           "MRR@10": mrr(ranks), "Recall@1": float(recall_at_k(ranks, 1).mean()),
           "Recall@5": float(recall_at_k(ranks, 5).mean())}
    tuning.append(row)
    return row


tokenizers = {name: make_tokenizer(v["lowercase"], v["stopwords"], v["stem"])
              for name, v in rcfg["tokenization_variants"].items()}
for name, tok in tokenizers.items():
    try_setting("R0", "tokenization", name, TfidfRetriever(texts, tok))
    try_setting("R1", "tokenization", name,
                BM25Retriever(texts, tok, **rcfg["bm25_default"]), **rcfg["bm25_default"])


def best(method: str) -> dict:
    return max((r for r in tuning if r["method"] == method), key=lambda r: r["MRR@10"])


tok_r0, tok_r1 = best("R0")["tokenization"], best("R1")["tokenization"]

# --- 2. Choose BM25's k1 and b, using its best tokenization ------------------------------
for k1 in rcfg["bm25_k1_grid"]:
    for b in rcfg["bm25_b_grid"]:
        try_setting("R1", "k1_b", tok_r1,
                    BM25Retriever(texts, tokenizers[tok_r1], k1, b), k1=k1, b=b)
best_r1 = best("R1")
selected = {"chosen_by": "MRR@10 on dev", "R0": {"tokenization": tok_r0},
            "R1": {"tokenization": best_r1["tokenization"], "k1": best_r1["k1"], "b": best_r1["b"]}}
pd.DataFrame(tuning).round(4).to_csv(RESULTS / "baselines_dev_tuning.csv", index=False)
(RESULTS / "baselines_selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")

# --- 3. Score the two chosen systems, with 95% intervals ---------------------------------
systems = {
    "R0": TfidfRetriever(texts, tokenizers[tok_r0]),
    "R1": BM25Retriever(texts, tokenizers[tok_r1], best_r1["k1"], best_r1["b"]),
}
text_by_id = dict(zip(ids, texts))
per_question = dev[["question_id", "title", "question", "gold_passage_id"]].copy()
rows, scores = [], {}
for name, retriever in systems.items():
    retrieved, ranks = run(retriever)
    per_question[f"{name}_rank"] = ranks
    per_question[f"{name}_top1"] = [r[0] if r else "" for r in retrieved]
    scores[name] = per_question_metrics(retrieved, dev, text_by_id, K_VALUES, CUTOFF)
    rows += mean_rows(name, scores[name], dev["title"], boot, cfg["seed"])
    times = milliseconds_per_query(retriever, dev["question"], DEPTH)
    rows.append({"system": name, "metric": "median_ms_per_query", "value": np.median(times),
                 "questions": len(times)})
rows += difference_rows("R1", "R0", scores, dev["title"], boot, cfg["seed"])

table = pd.DataFrame(rows).round(4)
table.to_csv(RESULTS / "baselines_dev.csv", index=False)
per_question.to_csv(RESULTS / "baselines_dev_per_question.csv", index=False)

by_article = pd.DataFrame({"title": dev["title"], "R0": scores["R0"]["MRR@10"],
                           "R1": scores["R1"]["MRR@10"]}).groupby("title").agg(
    questions=("R0", "size"), R0_MRR=("R0", "mean"), R1_MRR=("R1", "mean")).round(4)
by_article.to_csv(RESULTS / "baselines_dev_by_article.csv")

# --- 4. Real examples, drawn at random with the fixed seed (not hand-picked) -------------
r1_rank = per_question["R1_rank"]
groups = {"success_rank_1": r1_rank == 1, "near_miss_rank_2_to_10": (r1_rank > 1) & (r1_rank <= 10),
          "failure_not_in_top_10": r1_rank > 10}
examples = []
for label, mask in groups.items():
    chosen = per_question[mask]
    chosen = chosen.sample(min(5, len(chosen)), random_state=cfg["seed"])
    for q in chosen.itertuples():
        examples.append({"group": label, "group_size": int(mask.sum()), "question": q.question,
                         "article": q.title, "R0_rank": q.R0_rank, "R1_rank": q.R1_rank,
                         "answers": " | ".join(dev.loc[q.Index, "answers"]),
                         "gold_passage": text_by_id[q.gold_passage_id],
                         "R1_top_passage": text_by_id.get(q.R1_top1, "")})
pd.DataFrame(examples).to_csv(RESULTS / "baselines_dev_examples.csv", index=False)

# --- 5. Figure ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(len(K_VALUES))
for offset, name, label, color in [(-0.18, "R0", "R0: TF-IDF", BLUE), (0.18, "R1", "R1: BM25", ORANGE)]:
    part = table[(table["system"] == name) & table["metric"].str.startswith("Recall")]
    errors = [part["value"] - part["ci_low"], part["ci_high"] - part["value"]]
    ax.bar(x + offset, part["value"], 0.33, color=color, label=label)
    ax.errorbar(x + offset, part["value"], yerr=errors, fmt="none", ecolor="#666666",
                elinewidth=1, capsize=3)
    for xi, value in zip(x + offset, part["value"]):
        ax.text(xi, 0.03, f"{value:.2f}", ha="center",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
ax.set_xticks(x, [f"Recall@{k}" for k in K_VALUES])
ax.set(ylim=(0, 1), ylabel="Share of questions",
       title=f"Gold passage found in the top k (dev, {len(dev):,} questions, 95% intervals)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
save(fig, "baselines_dev_recall.png")

print(pd.DataFrame(tuning).round(4).to_string(index=False))
print("\nSelected:", json.dumps(selected))
print("\n" + table.to_string(index=False))
print("\n" + by_article.to_string())
