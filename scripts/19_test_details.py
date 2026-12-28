"""Explain the test results. Descriptive only: written after the test run, changes no setting.

1. How often S2 and S3 were shown the gold passage, and how often they then answered right.
2. Counts of the error categories (edit results/error_analysis_test.csv, rerun).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import ROOT
from src.data import load_questions

RESULTS = ROOT / "results"
lines = (RESULTS / "answers_test.jsonl").read_text(encoding="utf-8").splitlines()
answers = pd.DataFrame([json.loads(line) for line in lines])
gold = load_questions("test").set_index("question_id")["gold_passage_id"]
answers["gold_shown"] = [gold[q] in shown for q, shown in
                         zip(answers["question_id"], answers["passage_ids"])]

rows = []
for system in ["S2", "S3"]:
    part = answers[(answers["system"] == system) & answers["answerable"]]
    shown, missed = part[part["gold_shown"]], part[~part["gold_shown"]]
    rows.append({"system": system, "answerable": len(part),
                 "gold_shown": len(shown), "right_when_shown": int(shown["has_gold"].sum()),
                 "gold_not_shown": len(missed), "right_when_not_shown": int(missed["has_gold"].sum())})
table = pd.DataFrame(rows)
table.to_csv(RESULTS / "answers_test_gold_shown.csv", index=False)
print(table.to_string(index=False))

pair = answers[answers["system"].isin(["S2", "S3"])].pivot(index="question_id", columns="system", values="passage_ids")
same = sum(a == b for a, b in zip(pair["S2"], pair["S3"]))
(RESULTS / "answers_test_same_passage.json").write_text(
    json.dumps({"questions": len(pair), "same_passage_in_S2_and_S3": same}, indent=2), encoding="utf-8")
print(f"S2 and S3 were shown the same passage for {same} of {len(pair)} questions")

errors = pd.read_csv(RESULTS / "error_analysis_test.csv", encoding="utf-8-sig")
counts = errors["category"].value_counts().rename_axis("category").reset_index(name="failures")
counts.to_csv(RESULTS / "error_analysis_test_counts.csv", index=False)
print(counts.to_string(index=False))
