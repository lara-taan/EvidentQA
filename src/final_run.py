"""Rules for the single run on the TEST set.

1. scripts/13_freeze.py stores a fingerprint of every file that can change an answer or a score.
2. The test scripts refuse to start if any of those files has changed since.
3. With --quick, the same scripts run on a few DEV questions and write to data/quick/ instead.
   This checks the whole pipeline without touching the test set.
"""
import hashlib
import json
import sys
from pathlib import Path

from src.config import RESULTS, ROOT, load_config

FROZEN = RESULTS / "frozen_settings.json"
NOT_FROZEN = {"plots.py"}                            # only changes how charts look


def fingerprints() -> dict:
    files = [ROOT / "config.yaml", *sorted(RESULTS.glob("*_selected.json")),
             *sorted(p for p in (ROOT / "src").glob("*.py") if p.name not in NOT_FROZEN)]
    # Line endings are unified, so that git on Windows does not change the fingerprint.
    return {p.relative_to(ROOT).as_posix():
            hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}


def start() -> tuple[dict, bool, str, Path]:
    """Return (config, quick mode?, split, output folder), after checking the freeze."""
    cfg, quick = load_config(), "--quick" in sys.argv
    if quick:
        out = ROOT / "data" / "quick"
        out.mkdir(parents=True, exist_ok=True)
        return cfg, True, "dev", out
    if not FROZEN.exists():
        sys.exit("Not frozen yet: run scripts/13_freeze.py first.")
    frozen, now = json.loads(FROZEN.read_text(encoding="utf-8"))["files"], fingerprints()
    changed = sorted(f for f in frozen.keys() | now.keys() if frozen.get(f) != now.get(f))
    if changed:
        sys.exit(f"Changed since the freeze, so the test set must not be run: {changed}")
    return cfg, False, "test", RESULTS
