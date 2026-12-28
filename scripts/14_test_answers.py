"""Stage 14: run S0-S4 on the TEST sample, once, and score faithfulness.

Every generated answer is saved at once, so a stopped run continues where it left off.
If the answers file already exists it is reused: the test set is never answered twice.

Run:  python scripts/14_test_answers.py            (about an hour)
      python scripts/14_test_answers.py --quick    (rehearsal on a few dev questions)
Writes answers_test.jsonl (raw answers) and faithfulness_test_per_answer.csv
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import RESULTS
from src.data import load_answer_sample, load_passages
from src.evaluation import judge_answers
from src.faithfulness import FaithfulnessScorer, score_answers
from src.final_run import start
from src.systems import build_answer_systems

cfg, quick, split, out = start()
passages = load_passages()
text_by_id = dict(zip(passages["passage_id"], passages["text"]))
target = out / "answers_test.jsonl"
if quick or not target.exists():
    chosen = json.loads((RESULTS / "generation_selected.json").read_text(encoding="utf-8"))
    sizes = cfg["final"]["quick_sample" if quick else "test_sample"]
    sample = load_answer_sample(split, sizes, cfg["seed"])
    systems = build_answer_systems(cfg, passages)
    records = []
    for system in ("S0", "S1", "S2", "S3", "S4"):
        for q in sample.itertuples():
            if system == "S4" and not q.answerable:
                continue                              # no passage answers these questions
            records.append({"question_id": q.question_id, **systems.run(
                system, q.question, q.gold_passage_id, chosen["passages"], chosen["prompt"])})
        print(system, "done", flush=True)
    judge_answers(pd.DataFrame(records), sample).to_json(
        target, orient="records", lines=True, force_ascii=False)

answers = pd.read_json(target, lines=True)
to_score = answers[(answers["system"] != "S1") & ~answers["abstained"]].reset_index(drop=True)
scorer = FaithfulnessScorer(cfg["nli_model"], cfg["faithfulness"]["window_sizes"])
scored = score_answers(scorer, to_score, text_by_id, cfg["faithfulness"]["threshold"])
scored.drop(columns=["answers"]).round(4).to_csv(out / "faithfulness_test_per_answer.csv", index=False)
print(f"{len(answers)} answers, {len(scored)} scored for faithfulness")
