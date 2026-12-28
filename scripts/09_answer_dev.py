"""Stage 9: run S0-S4 on the same DEV questions, with the chosen prompt and passage count.

Run:  python scripts/09_answer_dev.py          (resumable)
Writes results/answers_dev.jsonl (every raw answer) and results/answers_dev_summary.csv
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
chosen = json.loads((RESULTS / "generation_selected.json").read_text(encoding="utf-8"))
sample = load_answer_sample("dev", cfg["generation"]["dev_sample"], cfg["seed"])
systems = build_answer_systems(cfg, load_passages())
records = []
for system in ("S0", "S1", "S2", "S3", "S4"):
    for q in sample.itertuples():
        if system == "S4" and not q.answerable:
            continue                                  # no passage answers these questions
        records.append({"question_id": q.question_id, **systems.run(
            system, q.question, q.gold_passage_id, chosen["passages"], chosen["prompt"])})
    print(system, "done", flush=True)

judged = judge_answers(pd.DataFrame(records), sample)
judged.to_json(RESULTS / "answers_dev.jsonl", orient="records", lines=True, force_ascii=False)
summary = pd.DataFrame([{"system": s, **answer_summary(g)} for s, g in judged.groupby("system")]).round(4)
summary.to_csv(RESULTS / "answers_dev_summary.csv", index=False)
print(summary.to_string(index=False))
