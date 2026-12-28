"""Stage 11: score how well the DEV answers are supported, and export some for hand labelling.

  - Refusals are never scored: they are reported separately.
  - S1 has no passages, so faithfulness does not apply to it.
  - The threshold comes from config.yaml; see scripts/10 and scripts/12 for how it was chosen.

Run:  python scripts/11_faithfulness_dev.py
Writes results/faithfulness_dev*.csv, and labels/dev_labels_TODO.csv if it does not exist
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.answering import has_words
from src.config import RESULTS, ROOT, load_config
from src.data import load_passages
from src.faithfulness import FaithfulnessScorer, score_answers

cfg = load_config()
fcfg, seed = cfg["faithfulness"], cfg["seed"]
passages = load_passages()
text_by_id = dict(zip(passages["passage_id"], passages["text"]))
answers = pd.read_json(RESULTS / "answers_dev.jsonl", lines=True)
scored = answers[(answers["system"] != "S1") & ~answers["abstained"]].reset_index(drop=True)
scorer = FaithfulnessScorer(cfg["nli_model"], fcfg["window_sizes"])

# --- 1. Automatic faithfulness -----------------------------------------------------------
scored = score_answers(scorer, scored, text_by_id, fcfg["threshold"])
scored.drop(columns=["answers"]).round(4).to_csv(RESULTS / "faithfulness_dev_per_answer.csv", index=False)

rows = []
for system, group in scored.groupby("system"):
    rows.append({"system": system, "answers_scored": len(group),
                 "refusals_not_scored": int(answers.loc[answers["system"] == system, "abstained"].sum()),
                 "mean_faithfulness": group["faithfulness"].mean(),
                 "fully_supported": group["fully_supported"].mean()})
summary = pd.DataFrame(rows).round(4)
summary.to_csv(RESULTS / "faithfulness_dev_summary.csv", index=False)
print(summary.to_string(index=False), f"\n(threshold {fcfg['threshold']})")

# --- 2. Correct and faithful are different things ----------------------------------------
answerable = scored[scored["answerable"]]
cross = answerable.groupby(["system", answerable["has_gold"].eq(1).rename("correct"), "fully_supported"]
                           ).size().rename("answers").reset_index()
cross.to_csv(RESULTS / "faithfulness_dev_crosstab.csv", index=False)
print("\n" + cross.to_string(index=False))

# --- 3. Export for hand labelling: system names hidden, order shuffled -------------------
target = ROOT / "labels" / "dev_labels_TODO.csv"
if target.exists():
    print(f"\n{target.name} already exists: left untouched, so no labels can be lost.")
else:
    # An answer without words has nothing to judge, so it is not worth your time.
    pool = scored[(scored["system"] != "S0") & scored["output"].map(has_words)].drop_duplicates(["question_id", "output"])
    # Unsupported answers are rare. Take up to half the sample from low scores, otherwise
    # there would be too few of them to set a threshold. Not a random sample, therefore:
    # it is only for setting the threshold, not for estimating how often answers are supported.
    low = pool[pool["min_entailment"] < 0.5]
    low = low.sample(min(len(low), fcfg["dev_labels"] // 2), random_state=seed)
    high = pool[pool["min_entailment"] >= 0.5]
    high = high.sample(min(len(high), fcfg["dev_labels"] - len(low)), random_state=seed)
    chosen = pd.concat([low, high]).sample(frac=1, random_state=seed).reset_index(drop=True)
    chosen.insert(0, "item", range(1, len(chosen) + 1))
    target.parent.mkdir(exist_ok=True)
    pd.DataFrame({
        "item": chosen["item"], "question": chosen["question"], "answer": chosen["output"],
        "passages": ["\n\n".join(f"[{n}] {text_by_id[p]}" for n, p in enumerate(ps, 1))
                     for ps in chosen["passage_ids"]],
        "label": "", "notes": "",
    }).to_csv(target, index=False, encoding="utf-8-sig")           # utf-8-sig: Excel shows accents
    chosen[["item", "question_id", "system", "min_entailment"]].to_csv(
        target.with_name("dev_labels_key.csv"), index=False)
    print(f"\nExported {len(chosen)} answers ({len(low)} low-scoring) to {target}")
