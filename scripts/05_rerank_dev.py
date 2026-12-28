"""Stage 5: run the cross-encoder (R4) on a fixed random sample of dev questions.

This is the slow step. Scores are saved after every question in data/cache/, so if it is
stopped, running it again continues where it left off.

Run:  python scripts/05_rerank_dev.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config
from src.data import load_dev_sample, load_passages
from src.neural import Embedder
from src.systems import CACHE, build_all

cfg = load_config()
sample = load_dev_sample(cfg)
texts, embedder = load_passages()["text"].tolist(), Embedder(cfg["embedding_model"], CACHE)
for variant in (cfg["retrieval"]["dense_variant"], cfg["retrieval"]["dense_alternative"]):
    # Built one after the other, so the second reuses the scores saved by the first.
    r4 = build_all(cfg, texts, embedder, variant)["R4"]
    start = time.time()
    for n, question in enumerate(sample["question"], start=1):
        r4.search(question, 10)
        if n % 50 == 0:
            print(f"{variant}: {n}/{len(sample)} questions, {time.time() - start:.0f} s", flush=True)
