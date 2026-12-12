"""Demo (demo/): the shipped model reproduces the project's scores, explanations add up, and the app runs."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
import scoring  # noqa: E402


@pytest.fixture(scope="module")
def demo():
    return scoring.load_models(), scoring.load_reference(), scoring.load_examples()


def test_scores_match_the_project(demo):
    models, ref, ex = demo
    assert np.allclose(scoring.score(models, ex, ref), ex["score"], atol=1e-4)


def test_flags_match_the_groups(demo):
    _, ref, ex = demo
    flagged = ex["score"] >= ref["thresholds"]["0.5%"]
    for group, (is_fraud, is_flagged) in {"Caught fraud": (1, True), "Missed fraud": (1, False),
                                          "False alarm": (0, True), "Normal": (0, False)}.items():
        rows = ex["group"] == group
        assert rows.sum() > 0
        assert (ex.loc[rows, "is_fraud"] == is_fraud).all() and (flagged[rows] == is_flagged).all()


def test_explanations_add_up(demo):
    models, ref, ex = demo
    for i in range(0, len(ex), 20):
        s, contrib = scoring.explain(models, ex.iloc[i], ref)
        assert s == pytest.approx(ex["score"].iat[i], abs=1e-4)
        assert contrib.sum() == pytest.approx(s, abs=1e-3)
        assert len(contrib) == len(ref["inputs"]) + 1                            # inputs + baseline


def test_top_share(demo):
    _, ref, _ = demo
    assert scoring.top_share(ref["thresholds"]["0.5%"], ref) == pytest.approx(0.5, abs=0.01)
    assert scoring.top_share(1e9, ref) == 0 and scoring.top_share(-1e9, ref) == 100
    s = np.linspace(-15, 10, 50)
    assert np.all(np.diff([scoring.top_share(v, ref) for v in s]) <= 0)          # higher score, smaller share


def test_app_runs():
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "demo" / "app.py"), default_timeout=120).run()
    assert not at.exception
    for group in at.sidebar.selectbox[0].options:
        at.sidebar.selectbox[0].set_value(group).run()
        assert not at.exception, group
    at.number_input[0].set_value(5000.0).run()                                   # change the amount
    assert not at.exception and at.info                                           # "inputs changed" note shown
