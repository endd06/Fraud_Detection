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
BATCH3 = ["errors_24h", "credential_errors_24h", "hour", "hour_share", "spend_24h_vs_usual"]
INPUTS_1 = BATCH1 + ["amount"] + ERRORS + ["channel", "MCC", "has_chip"]      # first model (M3)
INPUTS_2 = INPUTS_1 + BATCH2                                                  # with batch-2 features (M5)
BATCH4 = ["yearly_income", "per_capita_income_zipcode", "total_debt", "debt_to_income", "fico_score", "num_credit_cards",
          "card_type", "card_brand", "credit_limit", "card_age_months", "amount_vs_credit_limit", "use_chip"]
INPUTS_3 = INPUTS_2 + BATCH3                                                  # with batch-3 features (M9)
INPUTS_4 = INPUTS_3 + BATCH4                                                  # with customer and card data (M12)
CATEGORICAL = ["channel", "MCC", "card_type", "card_brand", "use_chip"]
INPUT_NAMES = {  # plain-English labels for charts and explanations
    "MCC": "Shop type (MCC)", "channel": "Channel (online / US / abroad)", "amount": "Amount",
    "distance_from_home_km": "Distance from home", "first_time_merchant": "First visit to merchant",
    "hour_share": "Unusual hour for this card", "hour": "Hour of day", "amount_vs_usual": "Amount vs card's usual",
    "first_time_mcc": "First use of shop type", "secs_since_prev_tx": "Time since previous transaction",
    "spend_24h_vs_usual": "24 h spend vs usual", "spend_24h": "Spend in last 24 h", "spend_1h": "Spend in last hour",
    "outside_home_state": "Outside home state", "tx_count_24h": "Transactions in last 24 h",
    "errors_24h": "Errors in last 24 h", "credential_errors_24h": "Card-detail errors in last 24 h",
    "has_chip": "Card has chip", "error_insufficient_balance": "Error: insufficient balance",
    "error_bad_pin": "Error: bad PIN", "error_technical_glitch": "Error: technical glitch",
    "error_bad_card_number": "Error: bad card number", "error_bad_cvv": "Error: bad CVV",
    "error_bad_expiration": "Error: bad expiration", "error_bad_zipcode": "Error: bad ZIP code",
}
BUDGET = 0.005                                                                # main measure (M1): top 0.5% flagged
NORMAL_SHARE = 0.20                                                           # share of normal train rows (M6)
TUNED = dict(learning_rate=0.1, early_stopping=False, min_samples_leaf=500, l2_regularization=1.0,
             max_iter=800)                                                    # settings from M7


def load_model_data(splits=("train", "validation")):
    """Inputs X, target y and split for the rows of the given splits. By default train and validation only: the
    test split (and the unlabelled hold-out) is loaded only when asked for explicitly (final test, M11)."""
    cols = ["tx_id", "User", "Card", "amount", "channel", "MCC"] + ERRORS
    labelled = pd.read_parquet(CLEANED / "transactions.parquet", columns=cols)
    channels = labelled["channel"].cat.categories                      # fixed codes, same in every call
    mccs = np.sort(labelled["MCC"].unique())                           # 109 shop types, all present in train
    feat = pd.read_parquet(FEATURES / "transactions_features.parquet")
    if "unlabelled" in splits:
        tx = pd.concat([labelled.astype({"channel": str}),
                        pd.read_parquet(CLEANED / "transactions_unlabelled.parquet", columns=cols).astype({"channel": str})])
        tx = tx.sort_values("tx_id", kind="stable").reset_index(drop=True)
    else:
        feat = feat[feat["split"] != "unlabelled"].reset_index(drop=True)
        tx = labelled
    assert (tx["tx_id"].to_numpy() == feat["tx_id"].to_numpy()).all(), "features and transactions not aligned"

    keep = feat["split"].isin(list(splits)).to_numpy()
    cards = load_table("cards", final=True).set_index(["User", "CARD INDEX"])["has_chip"]
    batches = [c for c in BATCH1 + BATCH2 + BATCH3 + BATCH4 if c in feat.columns]
    X = pd.concat([feat.loc[keep, batches].reset_index(drop=True),
                   tx.loc[keep, ["amount"] + ERRORS].reset_index(drop=True)], axis=1)
    X["channel"] = pd.Categorical(tx.loc[keep, "channel"], categories=channels).codes
    X["MCC"] = pd.Categorical(tx.loc[keep, "MCC"], categories=mccs).codes
    X["has_chip"] = cards.reindex(pd.MultiIndex.from_arrays([tx.loc[keep, "User"], tx.loc[keep, "Card"]])).to_numpy()
    X = X.astype("float32")
    y = feat.loc[keep, "is_fraud"].to_numpy()
    split = feat.loc[keep, "split"].astype(str).to_numpy()
    assert set(np.unique(split)) <= set(splits)
    return X, y, split


def sample_train(y, is_tr, seed, normal_share):
    """Row numbers of all train fraud rows plus a random share of train normal rows."""
    idx = np.flatnonzero(is_tr)
    return idx[(y[idx] == 1) | (np.random.default_rng(seed).random(len(idx)) < normal_share)]


def fit_hgb(X, y, idx, seed, **params):
    """Gradient-boosted trees as in M3; `params` override the M3 settings."""
    settings = dict(categorical_features=[c for c in CATEGORICAL if c in X.columns], early_stopping=True, validation_fraction=0.1,
                    n_iter_no_change=20, max_iter=500, random_state=seed)
    settings.update(params)
    return HistGradientBoostingClassifier(**settings).fit(X.iloc[idx], y[idx])


def caught_at(y, score, budget=BUDGET):
    """Number of fraud rows among the top `budget` share of scores."""
    n = int(np.ceil(budget * len(score)))
    return int(y[np.argpartition(-score, n - 1)[:n]].sum())


def pr_auc(y, score):
    return average_precision_score(y, score)


def fit_avg(X, y, is_tr, seeds):
    """The M8 model: one tuned model per seed, each on its own random sample; score with avg_score."""
    return [fit_hgb(X, y, sample_train(y, is_tr, seed, NORMAL_SHARE), seed, **TUNED) for seed in seeds]


def avg_score(models, X):
    """Average of the models' log-odds scores (decision_function), as in M8."""
    return np.mean([m.decision_function(X) for m in models], axis=0)


# ---- XGBoost on the GPU (M10)
XGB_PARAMS = dict(objective="binary:logistic", tree_method="hist", device="cuda", learning_rate=0.1, reg_lambda=1.0)


def to_xgb(X):
    """XGBoost needs integer-coded categories."""
    cats = [c for c in CATEGORICAL if c in X.columns]
    return X.astype({c: "int16" for c in cats}).astype({c: "category" for c in cats})


def fit_xgb(X, y, idx, seed, n_trees, quantile=False, **params):
    """One XGBoost model on the rows `idx` (X already converted with to_xgb). quantile=True builds a compressed
    QuantileDMatrix (needed to fit all ~20M train rows in GPU memory)."""
    import xgboost as xgb
    make = xgb.QuantileDMatrix if quantile else xgb.DMatrix
    d = make(X.iloc[idx], label=y[idx], enable_categorical=True)
    return xgb.train(XGB_PARAMS | {"seed": seed} | params, d, num_boost_round=n_trees)


def xgb_score(models, X, n_trees=None):
    """Average log-odds score of XGBoost models (optionally using only the first n_trees of each)."""
    import xgboost as xgb
    d = xgb.DMatrix(X, enable_categorical=True)
    rng = (0, n_trees) if n_trees else (0, 0)
    return np.mean([m.predict(d, iteration_range=rng, output_margin=True) for m in models], axis=0)
