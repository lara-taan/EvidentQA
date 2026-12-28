"""Stage 8: choose the prompt and the number of passages on DEV, using system S3.

First the prompts are compared with a fixed number of passages, then the passage counts
with the best prompt, then the other prompts with the best count. Selection uses the
balanced score (see src/evaluation.py); near-ties go to the setting with fewest passages.
Slow, but resumable: every answer is saved in data/cache/.

Run:  python scripts/08_tune_generation.py
Writes results/generation_dev_tuning.csv and results/generation_selected.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import RESULTS, load_config
from src.data import load_answer_sample, load_passages
from src.evaluation import answer_summary, judge_answers
from src.systems import build_answer_systems

cfg = load_config()
gcfg = cfg["generation"]
sample = load_answer_sample("dev", gcfg["dev_sample"], cfg["seed"])
systems = build_answer_systems(cfg, load_passages())
rows = []


def evaluate(prompt: str, k: int) -> None:
    records = [{"question_id": q.question_id, **systems.run("S3", q.question, q.gold_passage_id, k, prompt)}
               for q in sample.itertuples()]
    summary = answer_summary(judge_answers(pd.DataFrame(records), sample))
    rows.append({"prompt": prompt, "passages": k, **summary})
    print(prompt, k, {m: round(v, 3) for m, v in summary.items()}, flush=True)


def best() -> dict:
    top = max(r["balanced_score"] for r in rows)
    tied = [r for r in rows if r["balanced_score"] >= top - gcfg["tie_margin"]]
    return min(tied, key=lambda r: (r["passages"], -r["balanced_score"]))


for prompt in gcfg["prompt_variants"]:
    evaluate(prompt, gcfg["prompt_comparison_passages"])
prompt = best()["prompt"]
for k in gcfg["passage_counts"]:
    if k != gcfg["prompt_comparison_passages"]:
        evaluate(prompt, k)
# The best prompt could depend on the passage count, so try the others with the best count too.
k = best()["passages"]
for other in gcfg["prompt_variants"]:
    if not any(r["prompt"] == other and r["passages"] == k for r in rows):
        evaluate(other, k)

pd.DataFrame(rows).round(4).to_csv(RESULTS / "generation_dev_tuning.csv", index=False)
selected = {"chosen_by": "balanced_score on dev, near-ties to fewest passages", "generator": gcfg["model"],
            "prompt": best()["prompt"], "passages": best()["passages"]}
(RESULTS / "generation_selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
print("Selected:", json.dumps(selected))
