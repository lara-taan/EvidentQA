"""Stage 6: compare R0-R4 on DEV.

Two question sets:
  "all"     every answerable dev question: R0-R3
  "sample"  the fixed random sample that R4 also scored: R0-R4, all on the same questions

A name ending in "-128" uses the alternative chunking (config: dense_alternative).

Run scripts/05_rerank_dev.py first, then:  python scripts/06_compare_retrieval.py
Writes results/retrieval_dev*.csv and two figures.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.config import RESULTS, load_config
from src.data import load_dev_sample, load_passages, load_questions
from src.evaluation import (difference_rows, mean_rows, milliseconds_per_query,
                            per_question_metrics)
from src.metrics import gold_rank, reciprocal_rank
from src.neural import Embedder
from src.plots import AQUA, BLUE, INK, MUTED, ORANGE, plt, save
from src.systems import CACHE, build_all, tokenizer_from

cfg = load_config()
rcfg, boot, seed = cfg["retrieval"], cfg["bootstrap"], cfg["seed"]
K_VALUES, CUTOFF, CANDIDATES = rcfg["k_values"], rcfg["mrr_cutoff"], rcfg["rerank_candidates"]
passages = load_passages()
texts, ids = passages["text"].tolist(), passages["passage_id"].tolist()
text_by_id = dict(zip(ids, texts))
dev = load_questions("dev")
question_sets = {"all": dev[dev["answerable"]].reset_index(drop=True), "sample": load_dev_sample(cfg)}

embedder = Embedder(cfg["embedding_model"], CACHE)
systems = build_all(cfg, texts, embedder)
alternative = build_all(cfg, texts, embedder, rcfg["dense_alternative"])
systems.update({f"{name}-128": alternative[name] for name in ("R2", "R3", "R4")})

# --- 1. Scores and paired differences ----------------------------------------------------
COMPARISONS = [("R2", "R1"), ("R3", "R1"), ("R4", "R1"), ("R4", "R3"),
               ("R2-128", "R2"), ("R3-128", "R3"), ("R4-128", "R4"), ("R4-128", "R1")]
rows, scores, retrieved = [], {}, {}
for set_name, questions in question_sets.items():
    scores[set_name], retrieved[set_name] = {}, {}
    for name, retriever in systems.items():
        if set_name == "all" and name.startswith("R4"):
            continue                                       # R4 only ran on the sample
        hits = retriever.search_many(questions["question"].tolist(), CANDIDATES)
        retrieved[set_name][name] = [[ids[i] for i, _ in h] for h in hits]
        scores[set_name][name] = per_question_metrics(
            retrieved[set_name][name], questions, text_by_id, K_VALUES, CUTOFF)
        rows += [{"set": set_name, **row} for row in
                 mean_rows(name, scores[set_name][name], questions["title"], boot, seed)]
    for a, b in COMPARISONS:
        if a in scores[set_name] and b in scores[set_name]:
            rows += [{"set": set_name, **row} for row in
                     difference_rows(a, b, scores[set_name], questions["title"], boot, seed)]
table = pd.DataFrame(rows).round(4)
table.to_csv(RESULTS / "retrieval_dev.csv", index=False)

# --- 2. Does the advantage depend on shared words? ---------------------------------------
# Overlap = share of the question's words (stopwords removed, stemmed) in its gold passage.
sample = question_sets["sample"]
tokenize = tokenizer_from(cfg, "lowercase_stop_stem")
passage_words = {i: set(tokenize(t)) for i, t in text_by_id.items()}
overlap = [len(w & passage_words[g]) / max(len(w), 1) for w, g in
           zip((set(tokenize(q)) for q in sample["question"]), sample["gold_passage_id"])]
BANDS = ["low (up to 50%)", "medium (50-75%)", "high (over 75%)"]
band = pd.cut(overlap, [-0.01, 0.5, 0.75, 1.0], labels=BANDS)
by_overlap = pd.DataFrame({n: scores["sample"][n][f"MRR@{CUTOFF}"] for n in ("R1", "R2", "R3", "R4")})
by_overlap = by_overlap.groupby(band, observed=False).agg("mean").round(4)
by_overlap.insert(0, "questions", pd.Series(band).value_counts().reindex(BANDS).to_numpy())
by_overlap.to_csv(RESULTS / "retrieval_dev_by_overlap.csv", index_label="word_overlap")

# --- 3. How many candidates does the reranker need? (uses the saved scores) --------------
depth_rows = []
r3_hits = systems["R3"].search_many(sample["question"].tolist(), CANDIDATES)
for depth in (5, 10, CANDIDATES):
    ranks = []
    for question, gold, hits in zip(sample["question"], sample["gold_passage_id"], r3_hits):
        pair_scores = systems["R4"].score(question, [i for i, _ in hits[:depth]])
        ranks.append(gold_rank([ids[i] for i in sorted(pair_scores, key=lambda i: -pair_scores[i])], gold))
    depth_rows.append({"candidates": depth, f"MRR@{CUTOFF}": reciprocal_rank(ranks, CUTOFF).mean(),
                       "gold_among_candidates": np.isfinite(ranks).mean()})
depths = pd.DataFrame(depth_rows).round(4)
depths.to_csv(RESULTS / "retrieval_dev_rerank_depth.csv", index=False)

# --- 4. What changes between BM25 and the reranked hybrid, question by question ----------
ranks = pd.DataFrame({name: [gold_rank(r, g) for r, g in zip(lists, sample["gold_passage_id"])]
                      for name, lists in retrieved["sample"].items()})
per_question = pd.concat([sample[["question_id", "title", "question", "gold_passage_id"]],
                          ranks.add_suffix("_rank")], axis=1)
per_question["word_overlap"] = np.round(overlap, 3)
per_question.to_csv(RESULTS / "retrieval_dev_per_question.csv", index=False)
groups = {
    "fixed: R1 not first, R4 first": (ranks["R1"] > 1) & (ranks["R4"] == 1),
    "broken: R1 first, R4 not first": (ranks["R1"] == 1) & (ranks["R4"] > 1),
    "both first": (ranks["R1"] == 1) & (ranks["R4"] == 1),
    "neither first": (ranks["R1"] > 1) & (ranks["R4"] > 1),
}
examples = []
for label, mask in groups.items():
    chosen = per_question[mask].sample(min(6, int(mask.sum())), random_state=seed)
    for q in chosen.itertuples():
        examples.append({"group": label, "group_size": int(mask.sum()), "article": q.title,
                         "question": q.question, "answers": " | ".join(sample.loc[q.Index, "answers"]),
                         **{f"{n}_rank": ranks.loc[q.Index, n] for n in ("R1", "R2", "R3", "R4")},
                         "gold_passage": text_by_id[q.gold_passage_id],
                         "R4_top_passage": text_by_id[retrieved["sample"]["R4"][q.Index][0]]})
pd.DataFrame(examples).to_csv(RESULTS / "retrieval_dev_examples.csv", index=False)

# --- 5. Real time per question: no caches, one question at a time ------------------------
live = build_all(cfg, texts, embedder, use_rerank_cache=False)
embedder.cache_file = None                                 # from now on, embed every question
latency = []
for name, retriever in live.items():
    timed = sample["question"].head(rcfg["latency_questions"])
    retriever.search(timed.iloc[0], 10)                    # warm-up, not counted
    times = milliseconds_per_query(retriever, timed, 10)
    latency.append({"system": name, "median_ms": np.median(times),
                    "p95_ms": np.percentile(times, 95), "questions": len(times)})
latency = pd.DataFrame(latency).round(2)
latency.to_csv(RESULTS / "retrieval_dev_latency.csv", index=False)

# --- 6. Figures --------------------------------------------------------------------------
LABELS = {"R0": "R0: TF-IDF", "R1": "R1: BM25", "R2": "R2: Dense", "R3": "R3: Hybrid",
          "R4": "R4: Hybrid + reranker"}
fig, axes = plt.subplots(1, 3, figsize=(9.5, 3.2), sharey=True)
for ax, metric in zip(axes, ["Recall@1", "Recall@5", f"MRR@{CUTOFF}"]):
    part = table[(table["set"] == "sample") & (table["metric"] == metric)].set_index("system")
    part = part.loc[list(LABELS)]
    y = np.arange(len(part))[::-1]
    ax.hlines(y, part["ci_low"], part["ci_high"], color=BLUE, linewidth=2)
    ax.plot(part["value"], y, "o", color=BLUE, markersize=8, markeredgecolor="white")
    for yi, value in zip(y, part["value"]):
        ax.text(value, yi + 0.2, f"{value:.3f}", ha="center", color=INK)
    ax.set_yticks(y, list(LABELS.values()))
    ax.set(title=metric, xlim=(0.5, 1), ylim=(-0.5, len(part) - 0.3))
    ax.grid(axis="x", visible=True)
    ax.grid(axis="y", visible=False)
fig.suptitle(f"Retrieval on the same {len(sample)} dev questions, 95% intervals (axis starts at 0.5)",
             x=0.01, ha="left", fontsize=11, color=INK)
save(fig, "retrieval_dev.png")

fig, ax = plt.subplots(figsize=(7.5, 3.8))
x = np.arange(len(BANDS))
for offset, name, color in [(-0.27, "R1", BLUE), (0, "R2", ORANGE), (0.27, "R4", AQUA)]:
    ax.bar(x + offset, by_overlap[name], 0.25, color=color, label=LABELS[name])
    for xi, value in zip(x + offset, by_overlap[name]):
        ax.text(xi, value + 0.015, f"{value:.2f}", ha="center", color=INK)
ax.set_xticks(x, [f"{b}\n{n} questions" for b, n in zip(BANDS, by_overlap["questions"])])
ax.set(ylim=(0, 1.08), ylabel=f"MRR@{CUTOFF}", title="Retrieval by share of question words in the gold passage (dev)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
save(fig, "retrieval_dev_by_overlap.png")

wide = table[~table["system"].str.contains("minus")].pivot_table(
    index=["set", "system"], columns="metric", values="value")
print(wide.to_string())
print("\n" + table[table["system"].str.contains("minus")
                   & table["metric"].isin(["Recall@1", "Recall@5", f"MRR@{CUTOFF}"])].to_string(index=False))
print("\n" + by_overlap.to_string(), "\n\n" + depths.to_string(index=False))
print("\n" + latency.to_string(index=False))
print("\n" + "\n".join(f"{label}: {int(mask.sum())}" for label, mask in groups.items()))
