"""Collect the saved test answers into one small file for the online app. Runs no model.

Run:  python scripts/20_build_online_data.py     (after scripts/01_prepare_data.py)
Writes online/saved_answers.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import RESULTS, ROOT, load_config
from src.data import load_passages

answers = pd.read_json(RESULTS / "answers_test.jsonl", lines=True)
scores = pd.read_csv(RESULTS / "faithfulness_test_per_answer.csv").set_index(["question_id", "system"])
ranks = pd.read_csv(RESULTS / "retrieval_test_per_question.csv").set_index("question_id")
passages = load_passages().set_index("passage_id")

questions = []
for question_id, group in answers.groupby("question_id", sort=False):
    first = group.iloc[0]
    systems = {}
    for row in group.itertuples():
        saved = {"answer": row.output, "refused": bool(row.abstained), "cited": row.cited,
                 "passages": row.passage_ids, "has_gold": bool(row.has_gold)}
        if (question_id, row.system) in scores.index:        # refusals and S1 have no score
            score = scores.loc[(question_id, row.system)]
            saved.update(faithfulness=round(float(score["faithfulness"]), 3),
                         min_entailment=round(float(score["min_entailment"]), 3))
        systems[row.system] = saved
    item = {"question": first["question"], "article": first["title"].replace("_", " "),
            "answerable": bool(first["answerable"]), "gold_answers": first["answers"],
            "systems": systems}
    if item["answerable"]:                                   # null = not in the top 10
        found = ranks.loc[question_id]
        item["gold_ranks"] = {r: int(found[f"{r}_rank"]) if found[f"{r}_rank"] <= 10 else None
                              for r in ["R0", "R1", "R2", "R3", "R4"]}
    questions.append(item)
questions.sort(key=lambda q: (q["article"], q["question"]))

used = sorted({p for q in questions for s in q["systems"].values() for p in s["passages"]})
data = {"threshold": load_config()["faithfulness"]["threshold"], "questions": questions,
        "passages": {p: {"title": passages.loc[p, "title"].replace("_", " "),
                         "text": passages.loc[p, "text"]} for p in used}}
target = ROOT / "online" / "saved_answers.json"
target.write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding="utf-8", newline="\n")
print(f"{len(questions)} questions, {len(used)} passages, {target.stat().st_size / 1e6:.2f} MB")
