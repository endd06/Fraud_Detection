"""Build the files the demo app needs, so the app runs without the 24M-row dataset.

Run after 4_modelling/34_final_test and 38_explanations (needs data/ and data/models/). Writes:
  demo/model/final_{0,1,2}.ubj   the three XGBoost models of the final model (M11), averaged in the app
  demo/data/examples.csv         240 test-year transactions with their 25 model inputs and context
  demo/data/reference.json       test-year score distribution, alert thresholds, category codes
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np
import pandas as pd

from fraudlib.modelling import BUDGET, CLEANED, FEATURES, INPUT_NAMES, INPUTS_3, MODELS, load_model_data, to_xgb, xgb_score

OUT = ROOT / "demo"
(OUT / "model").mkdir(parents=True, exist_ok=True)
(OUT / "data").mkdir(parents=True, exist_ok=True)
COST_LEVEL = pd.read_csv(ROOT / "4_modelling" / "outputs" / "business_impact_choice.csv").set_index("review cost").loc[5.0, "chosen level (validation)"] / 100

# ---- model: CPU, so scores and explanations match the app exactly
final = joblib.load(MODELS / "final_xgb_avg3.joblib")
for i, m in enumerate(final):
    m.set_param({"device": "cpu"})
    m.save_model(OUT / "model" / f"final_{i}.ubj")

# ---- test-year scores
X, y, _ = load_model_data(("test",))
X = X[INPUTS_3]
score = xgb_score(final, to_xgb(X))
ids = pd.read_parquet(FEATURES / "transactions_features.parquet", columns=["tx_id", "split"])
ids = ids.loc[ids["split"] == "test", "tx_id"].to_numpy()
assert len(ids) == len(y)
desc = np.sort(score)[::-1]
thr = {"0.5%": float(desc[int(np.ceil(BUDGET * len(score))) - 1]),
       f"{100 * COST_LEVEL:.2f}%": float(desc[int(np.ceil(COST_LEVEL * len(score))) - 1])}

# ---- examples: fixed rule, seed 0
rng = np.random.default_rng(0)
flag = score >= thr["0.5%"]
groups = {"Caught fraud": (y == 1) & flag, "Missed fraud": (y == 1) & ~flag, "False alarm": (y == 0) & flag,
          "Normal": (y == 0) & ~flag}
sizes = {"Caught fraud": 60, "Missed fraud": 40, "False alarm": 40, "Normal": 100}
shap_ex = pd.read_csv(ROOT / "4_modelling" / "outputs" / "shap_examples.csv").drop_duplicates("tx_id")
pos = pd.Series(np.arange(len(ids)), index=ids)
rows = {int(pos[t]): f"Explained in README: {e.lower()}" for t, e in zip(shap_ex["tx_id"], shap_ex["example"])}
for g, mask in groups.items():
    pick = rng.choice(np.flatnonzero(mask), sizes[g], replace=False)
    rows.update({int(r): g for r in pick if int(r) not in rows})
r = np.array(sorted(rows))
ctx = pd.read_parquet(CLEANED / "transactions.parquet",
                      columns=["tx_id", "timestamp", "amount", "Merchant City", "merchant_country", "MCC", "channel"],
                      filters=[("tx_id", "in", [int(t) for t in ids[r]])]).set_index("tx_id").loc[ids[r]]
ex = pd.DataFrame({"tx_id": ids[r], "group": [rows[i] for i in r], "is_fraud": y[r],
                   "timestamp": ctx["timestamp"].dt.strftime("%Y-%m-%d %H:%M").to_numpy(),
                   "city": ctx["Merchant City"].to_numpy(), "country": ctx["merchant_country"].to_numpy(),
                   "score": score[r]})
ex = pd.concat([ex, X.iloc[r].reset_index(drop=True)], axis=1)
ex.to_csv(OUT / "data" / "examples.csv", index=False)

# ---- reference distribution and codes
mccs = np.sort(pd.read_parquet(CLEANED / "transactions.parquet", columns=["MCC"])["MCC"].unique())
chan = pd.read_parquet(CLEANED / "transactions.parquet", columns=["channel"])["channel"].cat.categories
qs = np.r_[np.linspace(0, 0.99, 991), np.linspace(0.99, 1, 1001)[1:]]   # fine resolution in the top 1%
ref = {"quantiles": qs.round(6).tolist(), "scores": np.quantile(score, qs).round(5).tolist(),
       "thresholds": thr, "n_test": int(len(score)), "inputs": INPUTS_3, "names": INPUT_NAMES,
       "mcc_codes": [int(m) for m in mccs], "channels": [str(c) for c in chan]}
(OUT / "data" / "reference.json").write_text(json.dumps(ref, indent=1), encoding="utf-8")
print(f"models, {len(ex)} examples ({ex['group'].value_counts().to_dict()}), thresholds {thr}")
