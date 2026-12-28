"""Stage 16: tables, intervals and figures from the saved test results. Runs no model.

Intervals resample whole articles. Differences are paired: same questions for both systems.

Run:  python scripts/16_test_summary.py [--quick]
Writes answers_test_summary.csv, answers_test_intervals.csv, faithfulness_test_crosstab.csv
and two figures
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.evaluation import answer_summary, mean_rows
from src.final_run import start
from src.plots import interval_panels

cfg, quick, split, out = start()
boot, seed = cfg["bootstrap"], cfg["seed"]
answers = pd.read_json(out / "answers_test.jsonl", lines=True)
faith = pd.read_csv(out / "faithfulness_test_per_answer.csv")

# One table per measure: rows = questions, columns = systems, empty where it does not apply.
title = answers.drop_duplicates("question_id").set_index("question_id")["title"]
answers["refused"] = answers["abstained"].astype(float)
wide = lambda data, column: data.pivot(index="question_id", columns="system", values=column)
MEASURES = {
    "has_gold": wide(answers[answers["answerable"]], "has_gold"),
    "token_f1": wide(answers[answers["answerable"]], "token_f1"),
    "unanswerable_refused": wide(answers[~answers["answerable"]], "refused"),
    "answerable_refused": wide(answers[answers["answerable"]], "refused"),
    "faithfulness": wide(faith, "faithfulness"),
}
rows = []
for measure, table in MEASURES.items():
    for system in table:
        values = table[system].dropna()
        rows += mean_rows(system, {measure: values}, title[values.index], boot, seed)
    for a, b in [("S3", "S2"), ("S4", "S3"), ("S3", "S1"), ("S3", "S0")]:
        if a in table and b in table:
            # For faithfulness: only questions that both systems answered.
            values = (table[a] - table[b]).dropna()
            rows += mean_rows(f"{a} minus {b}", {measure: values}, title[values.index], boot, seed)
intervals = pd.DataFrame(rows).round(4)
intervals.to_csv(out / "answers_test_intervals.csv", index=False)

summary = pd.DataFrame([{"system": s, **answer_summary(g)} for s, g in answers.groupby("system")])
faith_summary = faith.groupby("system").agg(answers_scored=("faithfulness", "size"),
                                            mean_faithfulness=("faithfulness", "mean"),
                                            fully_supported=("fully_supported", "mean"))
summary = summary.merge(faith_summary, on="system", how="left").round(4)
summary.to_csv(out / "answers_test_summary.csv", index=False)

usable = faith[faith["answerable"]]
cross = usable.groupby(["system", usable["has_gold"].eq(1).rename("correct"), "fully_supported"]
                       ).size().rename("answers").reset_index()
cross.to_csv(out / "faithfulness_test_crosstab.csv", index=False)

if not quick:
    retrieval = pd.read_csv(out / "retrieval_test.csv")
    n = int(retrieval["questions"].iloc[0])
    interval_panels(retrieval, {"Recall@1": "Recall@1", "Recall@5": "Recall@5", "MRR@10": "MRR@10"},
                    {"R0": "R0: TF-IDF", "R1": "R1: BM25", "R2": "R2: Dense", "R3": "R3: Hybrid",
                     "R4": "R4: Hybrid + reranker"},
                    f"Retrieval on {n:,} test questions, 95% intervals (axis starts at 0.5)",
                    "retrieval_test.png", xlim=(0.5, 1))
    interval_panels(intervals, {"has_gold": "Contains a right answer",
                                "unanswerable_refused": "Unanswerable refused",
                                "faithfulness": "Faithfulness (refusals left out)"},
                    {"S0": "S0: copied sentence", "S1": "S1: no passages", "S2": "S2: BM25",
                     "S3": "S3: best retriever", "S4": "S4: gold passage"},
                    "Answers on the test sample, 95% intervals", "answers_test.png", xlim=(-0.03, 1.08))
print(summary.to_string(index=False), "\n\n" + intervals.to_string(index=False), "\n\n" + cross.to_string(index=False))
