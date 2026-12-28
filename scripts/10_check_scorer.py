"""Stage 10: check that the faithfulness scorer works, on cases with a KNOWN answer (DEV).

  copied           S0 answers against their own passage. Copied word for word: must be supported.
  altered number   the same sentences with one number changed: must NOT be supported.
  other passage    S3 answers against another passage of the SAME article: mostly unsupported.
  other article    S3 answers against a passage of another article: must NOT be supported.

Each window setting is scored on all four, at the threshold in config.yaml and at a much lower
one (or the one suggested by scripts/12, if it has been run). No labels are needed.

Run:  python scripts/10_check_scorer.py
Writes results/scorer_check_dev.csv
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.answering import remove_citations
from src.config import RESULTS, load_config
from src.data import load_passages
from src.faithfulness import FaithfulnessScorer

SETTINGS = {"1": [1], "2": [2], "3": [3], "1+2": [1, 2], "1+2+3": [1, 2, 3]}
PER_CASE = 50                                     # answers per case, to keep this quick

cfg = load_config()
suggested = RESULTS / "threshold_dev.json"
other = json.loads(suggested.read_text(encoding="utf-8"))["threshold"] if suggested.exists() else 0.053
thresholds = [cfg["faithfulness"]["threshold"], other]
rng = np.random.default_rng(cfg["seed"])
passages = load_passages()
text_by_id = dict(zip(passages["passage_id"], passages["text"]))
answers = pd.read_json(RESULTS / "answers_dev.jsonl", lines=True)
answers = answers[~answers["abstained"]].sample(frac=1, random_state=cfg["seed"])


def change_number(sentence: str) -> str | None:
    """Add 3 to the first standalone whole number, e.g. "in 1889" -> "in 1892"."""
    match = re.search(r"(?<![\d.,])\d+(?![\d.,]*\d)", sentence)
    return match and sentence[:match.start()] + str(int(match.group()) + 3) + sentence[match.end():]


cases = []                                        # (case, answer, passage text)
for a in answers[answers["system"] == "S0"].itertuples():
    # S0 cites the passage it copied from, which is not always the first one shown.
    sentence, own = remove_citations(a.output), text_by_id[a.passage_ids[a.cited[-1] - 1]]
    cases.append(("copied", sentence, own))
    altered = change_number(sentence)
    if altered:
        cases.append(("altered number", altered, own))
for a in answers[answers["system"] == "S3"].itertuples():
    same = passages[(passages["title"] == a.title) & ~passages["passage_id"].isin(a.passage_ids)]
    other = passages[passages["title"] != a.title]
    cases.append(("other passage", a.output, rng.choice(same["text"].to_numpy())))
    cases.append(("other article", a.output, rng.choice(other["text"].to_numpy())))
cases = pd.DataFrame(cases, columns=["case", "answer", "passage"]).groupby("case").head(PER_CASE)

scorers = FaithfulnessScorer(cfg["nli_model"], [1])
for size in (1, 2, 3):                            # combined settings are the best of these
    scorers.window_sizes = [size]
    cases[f"size_{size}"] = [[d["entailment"] for d in scorers.entailments(a, [p])]
                             for a, p in zip(cases["answer"], cases["passage"])]
rows = []
for name, sizes in SETTINGS.items():
    # Best window per answer sentence, then the weakest sentence decides.
    score = [min(np.max([row[f"size_{s}"] for s in sizes], axis=0), default=0.0)
             for _, row in cases.iterrows()]
    for threshold in sorted(set(thresholds), reverse=True):
        supported = (pd.Series(score, index=cases.index) >= threshold).groupby(cases["case"]).mean()
        rows.append({"window_sentences": name, "threshold": threshold, **supported})
table = pd.DataFrame(rows).round(3)
table.to_csv(RESULTS / "scorer_check_dev.csv", index=False)
print("Share judged supported\n" + table.to_string(index=False))
print("\nAnswers per case:", cases["case"].value_counts().to_dict())
