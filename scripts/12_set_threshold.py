"""Stage 12 (optional): suggest a faithfulness threshold from DEV answers labelled by hand.

Labels: supported / partly supported / unsupported. They judge only whether the passages back
the answer, not whether it is true. "Partly supported" counts as not supported, a rule fixed
before any labelling.

First fill in every row of labels/dev_labels_TODO.csv. The threshold in config.yaml did not
come from this script: it is 0.5, kept after the known-answer checks in scripts/10.

Run:  python scripts/12_set_threshold.py
Writes results/threshold_dev.json. Then run scripts/10, which tests that threshold on
known-answer cases, before changing the one in config.yaml.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import RESULTS, ROOT
from src.faithfulness import choose_threshold, cohen_kappa

ALLOWED = {"supported", "partly supported", "unsupported"}


def read_labels(name: str) -> pd.DataFrame:
    table = pd.read_csv(ROOT / "labels" / name, encoding="utf-8-sig", dtype={"label": str})
    table["label"] = table["label"].fillna("").str.strip().str.lower()
    return table


labels = read_labels("dev_labels_TODO.csv")
if not labels["label"].isin(ALLOWED).all():
    sys.exit("Fill in every label in labels/dev_labels_TODO.csv first.")

merged = labels.merge(pd.read_csv(ROOT / "labels" / "dev_labels_key.csv"), on="item", validate="1:1")
score, supported = merged["min_entailment"], merged["label"] == "supported"


def agreement(threshold: float) -> dict:
    judged = score >= threshold
    return {"accuracy": round(float((judged == supported).mean()), 3),
            "kappa": round(cohen_kappa(judged, supported), 3),
            "wrongly_accepted": int((judged & ~supported).sum()),
            "wrongly_rejected": int((~judged & supported).sum())}


result = {"labels": merged["label"].value_counts().to_dict(),
          **choose_threshold(score, supported)}
# Measured on the same answers that set the threshold, so slightly optimistic.
result["agreement_at_chosen"] = agreement(result["threshold"])
result["agreement_at_0.5"] = agreement(0.5)
(RESULTS / "threshold_dev.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
print(json.dumps(result, indent=2))
