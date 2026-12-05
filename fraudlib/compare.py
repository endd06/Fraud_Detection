"""Model comparison (M16, M17): the same inputs and training rows for every model family."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from fraudlib.modelling import CATEGORICAL, fit_xgb, to_xgb, xgb_score


def signed_log(a):
    """log(1 + |x|) with the sign kept: tames heavy tails (e.g. seconds since the previous transaction)."""
    return np.sign(a) * np.log1p(np.abs(a))


def scaled_pipeline(columns, model):
    """Missing values -> median + indicator, signed log, standardise; categories one-hot. For linear models and MLPs."""
    cats = [c for c in CATEGORICAL if c in columns]
    nums = [c for c in columns if c not in cats]
    numeric = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                            FunctionTransformer(signed_log), StandardScaler())
    prep = ColumnTransformer([("num", numeric, nums),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), cats)])
    return make_pipeline(prep, model)


class XGBWrap:
    """XGBoost on the GPU with the M10 settings, behind the same fit / score interface."""

    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y):
        Xg = to_xgb(X)
        self.model = fit_xgb(Xg, y, np.arange(len(y)), self.seed, 800, max_depth=6)
        return self

    def score(self, X):
        return xgb_score([self.model], to_xgb(X))


class LGBMWrap:
    """LightGBM (CPU) with settings matching XGBoost: 800 trees, learning rate 0.1, 31 leaves, L2 penalty 1."""

    def __init__(self, seed):
        self.seed = seed

    def fit(self, X, y):
        import lightgbm as lgb
        cats = [c for c in CATEGORICAL if c in X.columns]
        self.cats = cats
        self.model = lgb.LGBMClassifier(n_estimators=800, learning_rate=0.1, num_leaves=31, reg_lambda=1.0,
                                        random_state=self.seed, verbose=-1)
        self.model.fit(self._prep(X), y, categorical_feature=cats)
        return self

    def _prep(self, X):
        return X.astype({c: "int16" for c in self.cats}) if hasattr(self, "cats") else X

    def score(self, X):
        return self.model.predict(self._prep(X), raw_score=True)


class SklearnWrap:
    """Any scikit-learn classifier; score = predicted fraud probability."""

    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def score(self, X):
        return self.model.predict_proba(X)[:, 1]


class IsolationWrap:
    """Isolation Forest: unsupervised, never sees the fraud labels; score = how isolated (unusual) a row is."""

    def __init__(self, columns, seed):
        self.model = make_pipeline(
            ColumnTransformer([("num", SimpleImputer(strategy="median"), [c for c in columns if c not in CATEGORICAL]),
                               ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32),
                                [c for c in CATEGORICAL if c in columns])]),
            IsolationForest(n_estimators=200, max_samples=256, random_state=seed, n_jobs=-1))

    def fit(self, X, y):
        self.model.fit(X)            # labels deliberately unused
        return self

    def score(self, X):
        return -self.model.score_samples(X)


def make_models(columns, seed):
    return {
        "Logistic regression": SklearnWrap(scaled_pipeline(columns, LogisticRegression(max_iter=500, C=1.0))),
        "Random forest": SklearnWrap(RandomForestClassifier(n_estimators=100, min_samples_leaf=50, max_features="sqrt",
                                                            n_jobs=-1, random_state=seed)),
        "Neural network (MLP)": SklearnWrap(scaled_pipeline(columns, MLPClassifier(
            hidden_layer_sizes=(64, 32), batch_size=2048, learning_rate_init=1e-3, max_iter=30, early_stopping=True,
            n_iter_no_change=4, random_state=seed))),
        "LightGBM": LGBMWrap(seed),
        "XGBoost": XGBWrap(seed),
        "Isolation Forest (no labels)": IsolationWrap(columns, seed),
    }
