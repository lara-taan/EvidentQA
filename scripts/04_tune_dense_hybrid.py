"""Stage 4: tune R2 (dense) and R3 (hybrid) on DEV, using all answerable dev questions.

Run:  python scripts/04_tune_dense_hybrid.py
Writes results/neural_dev_tuning.csv and results/neural_selected.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import RESULTS, load_config
from src.data import load_passages, load_questions
from src.metrics import gold_rank, recall_at_k, reciprocal_rank
from src.neural import Embedder, reciprocal_rank_fusion
from src.systems import CACHE, build_dense, build_lexical

cfg = load_config()
rcfg = cfg["retrieval"]
passages, dev = load_passages(), load_questions("dev")
dev = dev[dev["answerable"]].reset_index(drop=True)
texts, ids = passages["text"].tolist(), passages["passage_id"].tolist()
embedder = Embedder(cfg["embedding_model"], CACHE)
rows = []


def evaluate(method: str, hits: list, **settings) -> None:
    ranks = [gold_rank([ids[i] for i, _ in h], g) for h, g in zip(hits, dev["gold_passage_id"])]
    rows.append({"method": method, **settings,
                 "MRR@10": reciprocal_rank(ranks, rcfg["mrr_cutoff"]).mean(),
                 **{f"Recall@{k}": recall_at_k(ranks, k).mean() for k in (1, 5, 10, 20)}})


# Search once to the largest depth; each fusion setting then reuses these rankings.
questions, max_depth = dev["question"].tolist(), max(rcfg["rrf_depth_grid"])
bm25_hits = build_lexical(cfg, texts)["R1"].search_many(questions, max_depth)
dense_hits = {}
for variant in rcfg["dense_variants"]:
    retriever = build_dense(cfg, texts, embedder, variant)
    dense_hits[variant] = retriever.search_many(questions, max_depth)
    evaluate("R2", dense_hits[variant], variant=variant, chunks=len(retriever.chunk_vectors))

selected = {"chosen_by": "MRR@10 on dev", "R3": {}}
for variant in (rcfg["dense_variant"], rcfg["dense_alternative"]):
    for constant in rcfg["rrf_constant_grid"]:
        for depth in rcfg["rrf_depth_grid"]:
            fused = [reciprocal_rank_fusion([[i for i, _ in a[:depth]], [i for i, _ in b[:depth]]],
                                            constant)
                     for a, b in zip(bm25_hits, dense_hits[variant])]
            evaluate("R3", fused, variant=variant, constant=constant, depth=depth)
    best = max((r for r in rows if r["method"] == "R3" and r["variant"] == variant),
               key=lambda r: r["MRR@10"])
    selected["R3"][variant] = {"constant": best["constant"], "depth": best["depth"]}

table = pd.DataFrame(rows).round(4)
table.to_csv(RESULTS / "neural_dev_tuning.csv", index=False)
(RESULTS / "neural_selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
print(table.to_string(index=False))
print("\nSelected:", json.dumps(selected))
