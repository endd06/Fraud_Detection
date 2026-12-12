"""Scoring for the demo: load the final model from demo/, score one transaction and explain it (TreeSHAP)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

HERE = Path(__file__).resolve().parent


def load_models():
    return [xgb.Booster(model_file=str(HERE / "model" / f"final_{i}.ubj")) for i in range(3)]


def load_reference():
    return json.loads((HERE / "data" / "reference.json").read_text(encoding="utf-8"))


def load_examples():
    return pd.read_csv(HERE / "data" / "examples.csv")


def to_frame(rows, ref):
    """The 25 model inputs, with the category codes the model was trained on. `rows`: one row (Series) or a DataFrame."""
    X = (rows.to_frame().T if isinstance(rows, pd.Series) else rows)[ref["inputs"]].astype("float32").reset_index(drop=True)
    for col, n in [("channel", len(ref["channels"])), ("MCC", len(ref["mcc_codes"]))]:   # int16 codes, as in training
        X[col] = pd.Categorical(X[col].astype("int16"), categories=pd.Index(np.arange(n, dtype="int16")))
    return X


def score(models, rows, ref):
    """Average log-odds score of the three models (as in fraudlib.modelling.xgb_score)."""
    d = xgb.DMatrix(to_frame(rows, ref), enable_categorical=True)
    return np.mean([m.predict(d, output_margin=True) for m in models], axis=0)


def explain(models, row, ref):
    """Score and per-input contributions for one row; the last contribution is the baseline. They add up to the score."""
    d = xgb.DMatrix(to_frame(row, ref), enable_categorical=True)
    s = float(np.mean([m.predict(d, output_margin=True)[0] for m in models]))
    contrib = np.mean([m.predict(d, pred_contribs=True)[0] for m in models], axis=0)
    if abs(contrib.sum() - s) > 1e-3:
        raise ValueError("explanation does not add up to the score")
    return s, contrib


def top_share(s, ref):
    """Share (%) of test-year transactions scoring at least this high: 0.5 means top 0.5%."""
    return 100 * (1 - float(np.interp(s, ref["scores"], ref["quantiles"], left=0.0, right=1.0)))
