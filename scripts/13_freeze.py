"""Stage 13: freeze all settings before the test set is run. See src/final_run.py.

Run:  python scripts/13_freeze.py
Writes results/frozen_settings.json
"""
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RESULTS
from src.final_run import FROZEN, fingerprints

if (RESULTS / "answers_test.jsonl").exists() or (RESULTS / "retrieval_test.csv").exists():
    sys.exit("The test set has already been run: settings can no longer be frozen again.")
FROZEN.write_text(json.dumps({"frozen_at": datetime.now().isoformat(timespec="seconds"),
                              "files": fingerprints()}, indent=2), encoding="utf-8")
print(FROZEN.read_text(encoding="utf-8"))
