"""Stage 7: time a generator on 10 real dev prompts, to choose one this computer can run.

Run:  python scripts/07_time_generator.py small 10     (size, number of prompts)
Writes results/generator_timing_<size>.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from src.config import RESULTS, load_config
from src.data import load_dev_sample, load_passages
from src.generation import Generator
from src.prompts import build_messages
from src.systems import build_lexical

size, n_prompts = sys.argv[1], int(sys.argv[2])
cfg = load_config()
texts = load_passages()["text"].tolist()
bm25 = build_lexical(cfg, texts)["R1"]
generator = Generator(cfg["generators"][size])               # no cache: real times
generator.load()
rows = []
for question in load_dev_sample(cfg)["question"].head(n_prompts):
    passages = [texts[i] for i, _ in bm25.search(question, 3)]
    row = generator.generate(build_messages(question, passages, "rules"))
    rows.append(row)
    print(f"{row['seconds']:6.1f} s | {row['prompt_tokens']} prompt tokens | {row['text']}", flush=True)
seconds = [r["seconds"] for r in rows]
report = {"model": cfg["generators"][size], "prompts": len(rows), "passages_per_prompt": 3,
          "median_seconds": float(np.median(seconds)), "mean_seconds": round(float(np.mean(seconds)), 2),
          "mean_prompt_tokens": float(np.mean([r["prompt_tokens"] for r in rows]))}
(RESULTS / f"generator_timing_{size}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
