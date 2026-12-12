"""Shared modelling code (fraudlib/modelling.py, fraudlib/compare.py): the main measure, training samples, scoring."""
import numpy as np
import pandas as pd
import pytest

from fraudlib.compare import signed_log
from fraudlib.modelling import BUDGET, CATEGORICAL, INPUT_NAMES, INPUTS_3, caught_at, fit_xgb, pr_auc, sample_train, to_xgb, xgb_score


def test_final_inputs():
    assert len(INPUTS_3) == 25 and len(set(INPUTS_3)) == 25
    assert all(c in INPUT_NAMES for c in INPUTS_3)
    assert BUDGET == 0.005


def test_caught_at_counts_fraud_in_the_top_share():
    y = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 1])
    score = np.array([9, 8, 1, 7, 2, 3, 4, 5, 6, 0])
    assert caught_at(y, score, budget=0.3) == 2            # top 3 = scores 9, 8, 7 -> 2 fraud
    assert caught_at(y, score, budget=1.0) == 3
    assert caught_at(y, score, budget=0.01) == 1           # at least one row is flagged


def test_pr_auc_bounds():
    y = np.array([0, 0, 1, 1])
    assert pr_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert pr_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) < 0.6


def test_sample_train_keeps_all_fraud_and_a_share_of_normal_rows():
    rng = np.random.default_rng(0)
    y = (rng.random(100_000) < 0.01).astype(int)
    is_tr = np.arange(len(y)) < 80_000
    idx = sample_train(y, is_tr, seed=3, normal_share=0.2)
    assert is_tr[idx].all()                                                       # never outside the training rows
    assert set(np.flatnonzero(is_tr & (y == 1))) <= set(idx)                     # every training fraud row
    normal_share = (y[idx] == 0).sum() / (is_tr & (y == 0)).sum()
    assert normal_share == pytest.approx(0.2, abs=0.01)
    assert np.array_equal(idx, sample_train(y, is_tr, seed=3, normal_share=0.2))  # same seed, same rows
    assert not np.array_equal(idx, sample_train(y, is_tr, seed=4, normal_share=0.2))


def test_to_xgb_makes_categories():
    X = pd.DataFrame({"amount": [1.0, 2.0], "channel": [0.0, 2.0], "MCC": [5.0, 108.0]}, dtype="float32")
    Xg = to_xgb(X)
    assert Xg["amount"].dtype == "float32"
    for c in ["channel", "MCC"]:
        assert c in CATEGORICAL and isinstance(Xg[c].dtype, pd.CategoricalDtype)


def test_fit_and_score_xgboost_on_cpu():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"amount": rng.uniform(0, 100, 2000), "channel": rng.integers(0, 3, 2000)}).astype("float32")
    y = ((X["channel"] == 2) & (X["amount"] > 50)).astype(int).to_numpy()
    Xg = to_xgb(X)
    models = [fit_xgb(Xg, y, np.arange(len(y)), seed, 20, device="cpu", max_depth=3) for seed in (0, 1)]
    s = xgb_score(models, Xg)
    assert s.shape == (len(y),)
    assert np.allclose(s, np.mean([xgb_score([m], Xg) for m in models], axis=0), atol=1e-5)  # average of margins
    assert caught_at(y, s, budget=y.mean()) == y.sum()                          # learns the simple rule


def test_signed_log_keeps_sign_and_order():
    a = np.array([-1000.0, -1.0, 0.0, 1.0, 1000.0])
    out = signed_log(a)
    assert out[2] == 0 and np.all(np.diff(out) > 0) and np.allclose(out, -out[::-1])
