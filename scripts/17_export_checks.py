"""Stage 17: export test answers for the AUTHOR to label, and S3 failures to read.

  labels/test_labels_TODO.csv     60 answers, system names hidden, order shuffled. A plain random
                                  sample (20 each from S2, S3, S4), so agreement measured on it
                                  describes typical answers. S0 is left out: it only copies.
  labels/test_labels_key.csv      which system wrote each one, and its score. DO NOT OPEN before
                                  labelling.
  errors_test_S3.csv              random S3 failures with everything needed to explain them

Run:  python scripts/17_export_checks.py [--quick]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.answering import has_words
from src.config import ROOT
from src.data import load_passages, load_questions
from src.final_run import start

cfg, quick, split, out = start()
seed, wanted = cfg["seed"], 6 if quick else cfg["final"]["human_labels"]
labels = out if quick else ROOT / "labels"
labels.mkdir(exist_ok=True)
passages = load_passages()
text_by_id = dict(zip(passages["passage_id"], passages["text"]))
answers = pd.read_json(out / "answers_test.jsonl", lines=True)
faith = pd.read_csv(out / "faithfulness_test_per_answer.csv")

# --- 1. Blind sample for hand labels -----------------------------------------------------
target = labels / "test_labels_TODO.csv"
if target.exists() and not quick:
    print(f"{target.name} already exists: left untouched, so no labels can be lost.")
else:
    pool = answers[answers["system"].isin(["S2", "S3", "S4"]) & ~answers["abstained"]
                   & answers["output"].map(has_words)].sample(frac=1, random_state=seed)
    # Two systems often give the same answer from the same passage: label it only once.
    pool = pool[~pool.assign(shown=pool["passage_ids"].map(tuple)).duplicated(["question_id", "output", "shown"])]
    chosen = pool.groupby("system").head(wanted // 3).sample(frac=1, random_state=seed)
    chosen = chosen.merge(faith[["question_id", "system", "min_entailment", "faithfulness", "fully_supported"]],
                          on=["question_id", "system"], validate="1:1")
    chosen.insert(0, "item", range(1, len(chosen) + 1))
    pd.DataFrame({
        "item": chosen["item"], "question": chosen["question"], "answer": chosen["output"],
        "passages": ["\n\n".join(f"[{n}] {text_by_id[p]}" for n, p in enumerate(ps, 1))
                     for ps in chosen["passage_ids"]],
        "label": "", "notes": "",
    }).to_csv(target, index=False, encoding="utf-8-sig")          # utf-8-sig: Excel shows accents
    chosen[["item", "question_id", "system", "min_entailment", "faithfulness", "fully_supported"]].to_csv(
        labels / "test_labels_key.csv", index=False)
    print(f"Exported {len(chosen)} answers to {target}")

# --- 2. S3 failures: no right answer, or an answer to an unanswerable question -----------
s3 = answers[answers["system"] == "S3"].merge(
    load_questions(split)[["question_id", "gold_passage_id"]], on="question_id").merge(
    faith.loc[faith["system"] == "S3", ["question_id", "min_entailment", "fully_supported"]],
    on="question_id", how="left")
s3["gold_shown"] = [g in shown for g, shown in zip(s3["gold_passage_id"], s3["passage_ids"])]
failed = s3[(s3["answerable"] & s3["has_gold"].ne(1)) | (~s3["answerable"] & ~s3["abstained"])]
kinds = pd.Series({
    "answerable, gold passage not shown": int((failed["answerable"] & ~failed["gold_shown"]).sum()),
    "answerable, gold shown, refused": int((failed["answerable"] & failed["gold_shown"] & failed["abstained"]).sum()),
    "answerable, gold shown, wrong answer": int((failed["answerable"] & failed["gold_shown"] & ~failed["abstained"]).sum()),
    "unanswerable, but answered": int((~failed["answerable"]).sum()),
}, name="failures")
kinds.to_csv(out / "errors_test_S3_counts.csv", index_label="kind")
sample = failed.sample(min(len(failed), cfg["final"]["errors_to_read"]), random_state=seed)
pd.DataFrame({
    "question_id": sample["question_id"], "article": sample["title"], "question": sample["question"],
    "gold_answers": sample["answers"].map(" | ".join), "output": sample["output"],
    "gold_shown": sample["gold_shown"], "refused": sample["abstained"],
    "min_entailment": sample["min_entailment"],
    "passage_shown": [text_by_id[p[0]] for p in sample["passage_ids"]],
    "gold_passage": [text_by_id[g] for g in sample["gold_passage_id"]],
}).to_csv(out / "errors_test_S3.csv", index=False)
print(f"{len(failed)} S3 failures out of {len(s3)}, {len(sample)} exported\n{kinds.to_string()}")
