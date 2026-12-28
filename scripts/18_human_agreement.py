"""Stage 18: compare the automatic faithfulness score with the AUTHOR's own labels.

First fill the `label` column of labels/test_labels_TODO.csv with one of:
    supported / partly supported / unsupported
Judge only whether the passage backs the answer, not whether it is true. "Partly supported"
counts as not supported. There is no fallback: without human labels the result is PENDING.

Run:  python scripts/18_human_agreement.py
Writes results/human_agreement_test.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.config import RESULTS, ROOT
from src.faithfulness import cohen_kappa

labels = pd.read_csv(ROOT / "labels" / "test_labels_TODO.csv", encoding="utf-8-sig", dtype={"label": str})
labels["label"] = labels["label"].fillna("").str.strip().str.lower()
bad = labels[~labels["label"].isin({"supported", "partly supported", "unsupported"})]
if len(bad):
    sys.exit(f"PENDING: {len(bad)} of {len(labels)} rows have no valid label (items {bad['item'].tolist()}).")
merged = labels.merge(pd.read_csv(ROOT / "labels" / "test_labels_key.csv"), on="item", validate="1:1")
human, automatic = merged["label"] == "supported", merged["fully_supported"].astype(bool)
report = {"answers": len(merged), "labels": merged["label"].value_counts().to_dict(),
          "accuracy": round(float((human == automatic).mean()), 3),
          "cohen_kappa": round(cohen_kappa(human, automatic), 3),
          "scorer_accepted_human_did_not": int((automatic & ~human).sum()),
          "human_accepted_scorer_did_not": int((human & ~automatic).sum())}
(RESULTS / "human_agreement_test.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
print(json.dumps(report, indent=2))
