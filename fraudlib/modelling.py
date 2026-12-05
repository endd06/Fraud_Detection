"""Shared modelling code: load model inputs (train + validation only), sample training rows, fit, and score."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

from fraudlib.cleaning import CLEANED, ROOT, load_table

FEATURES = ROOT / "data" / "features"
MODELS = ROOT / "data" / "models"

ERRORS = ["error_insufficient_balance", "error_bad_pin", "error_technical_glitch", "error_bad_card_number",
          "error_bad_cvv", "error_bad_expiration", "error_bad_zipcode"]
BATCH1 = ["outside_home_state", "secs_since_prev_tx", "tx_count_24h", "first_time_merchant", "amount_vs_usual"]
BATCH2 = ["first_time_mcc", "distance_from_home_km", "spend_1h", "spend_24h"]
INPUTS_1 = BATCH1 + ["amount"] + ERRORS + ["channel", "MCC", "has_chip"]      # first model (M3)
INPUTS_2 = INPUTS_1 + BATCH2                                                  # with batch-2 features (M5)
CATEGORICAL = ["channel", "MCC"]
BUDGET = 0.005                                                                # main measure (M1): top 0.5% flagged


def load_model_data():
    """Inputs X, target y and split for the train and validation rows. The test split is never returned."""
    feat = pd.read_parquet(FEATURES / "transactions_features.parquet")
    feat = feat[feat["split"] != "unlabelled"].reset_index(drop=True)
    tx = pd.read_parquet(CLEANED / "transactions.parquet", columns=["tx_id", "User", "Card", "amount", "channel", "MCC"] + ERRORS)
    assert (tx["tx_id"].to_numpy() == feat["tx_id"].to_numpy()).all(), "features and transactions not aligned"

    keep = feat["split"].isin(["train", "validation"]).to_numpy()
    cards = load_table("cards", final=True).set_index(["User", "CARD INDEX"])["has_chip"]
    X = pd.concat([feat.loc[keep, BATCH1 + BATCH2].reset_index(drop=True),
                   tx.loc[keep, ["amount"] + ERRORS].reset_index(drop=True)], axis=1)
    X["channel"] = tx.loc[keep, "channel"].cat.codes.to_numpy()
    X["MCC"] = pd.Categorical(tx.loc[keep, "MCC"]).codes
    X["has_chip"] = cards.reindex(pd.MultiIndex.from_arrays([tx.loc[keep, "User"], tx.loc[keep, "Card"]])).to_numpy()
    X = X.astype("float32")
    y = feat.loc[keep, "is_fraud"].to_numpy()
    split = feat.loc[keep, "split"].astype(str).to_numpy()
    assert not np.isin(split, ["test", "unlabelled"]).any()
    return X, y, split


def sample_train(y, is_tr, seed, normal_share):
    """Row numbers of all train fraud rows plus a random share of train normal rows."""
    idx = np.flatnonzero(is_tr)
    return idx[(y[idx] == 1) | (np.random.default_rng(seed).random(len(idx)) < normal_share)]


def fit_hgb(X, y, idx, seed, **params):
    """Gradient-boosted trees as in M3; `params` override the M3 settings."""
    settings = dict(categorical_features=CATEGORICAL, early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=20, max_iter=500, random_state=seed)
    settings.update(params)
    return HistGradientBoostingClassifier(**settings).fit(X.iloc[idx], y[idx])


def caught_at(y, score, budget=BUDGET):
    """Number of fraud rows among the top `budget` share of scores."""
    n = int(np.ceil(budget * len(score)))
    return int(y[np.argpartition(-score, n - 1)[:n]].sum())


def pr_auc(y, score):
    return average_precision_score(y, score)
