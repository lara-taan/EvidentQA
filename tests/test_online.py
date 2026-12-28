"""The online app: its saved data must match the results, and every view must open."""
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from online.streamlit_app import FILTERS, SYSTEMS, load, outcome
from src.config import RESULTS, ROOT


def test_saved_data_matches_the_reported_results():
    data = load()
    summary = pd.read_csv(RESULTS / "answers_test_summary.csv").set_index("system")
    for system in SYSTEMS:
        pairs = [(q, q["systems"][system]) for q in data["questions"] if system in q["systems"]]
        right = [a["has_gold"] for q, a in pairs if q["answerable"]]
        assert sum(right) / len(right) == pytest.approx(summary.loc[system, "has_gold"], abs=1e-3)
        scores = [a["faithfulness"] for _, a in pairs if "faithfulness" in a]
        if scores:
            assert sum(scores) / len(scores) == pytest.approx(
                summary.loc[system, "mean_faithfulness"], abs=1e-3)


def test_outcome_covers_refusals_and_answers():
    def label(answerable, refused, has_gold=False):
        return outcome({"answerable": answerable}, {"refused": refused, "has_gold": has_gold})
    assert label(False, True) == "Right to refuse"
    assert label(False, False) == "Should have refused"
    assert label(True, True) == "Should have answered"
    assert label(True, False, True) == "Contains a gold answer"


def test_every_system_and_filter_opens_without_error():
    app = AppTest.from_file(str(ROOT / "online" / "streamlit_app.py"), default_timeout=30).run()
    for system in SYSTEMS:
        for wanted in FILTERS:
            app.selectbox[0].set_value(system)
            app.selectbox[1].set_value(wanted).run()
            assert not app.exception
