"""Portfolio figures for the README and the summary PDF -> reports/figures/*.png

Run after 4_modelling/34_final_test (needs data/cleaned, data/features and the saved models; uses the GPU for
scoring when available). Numbers in PROGRESS are the validation results recorded in DECISIONS.md (M2-M10).
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fraudlib.modelling import CLEANED, INPUTS_3, MODELS, load_model_data, to_xgb, xgb_score

OUT = ROOT / "reports" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# ---- style: light surface, recessive axes, text in text inks (dataviz reference palette)
SURFACE, TEXT, TEXT2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 24, "axes.titlecolor": TEXT, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False,
})


def subtitle(ax, text):
    ax.text(0, 1.015, text, transform=ax.transAxes, color=TEXT2, fontsize=9.5, va="bottom")


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("->", (OUT / name).relative_to(ROOT))


# ---- 1. progress across stages (validation, recorded results)
PROGRESS = [  # (stage, % of validation fraud caught at 0.5% alerts, decision)
    ("Random guess", 0.6, "M1"), ("One-line rule", 54.1, "M2"), ("First model", 56.8, "M3"),
    ("+ feature batch 2", 59.9, "M5"), ("Tuned, average of 3", 66.3, "M8"),
    ("+ feature batch 3", 74.7, "M9"), ("XGBoost on GPU", 75.2, "M10"),
]
fig, ax = plt.subplots(figsize=(8, 4.2))
names, vals = [p[0] for p in PROGRESS][::-1], [p[1] for p in PROGRESS][::-1]
bars = ax.barh(names, vals, color=BLUE, height=0.55)
for b, v in zip(bars, vals):
    ax.text(v + 1, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", color=TEXT, fontsize=9.5)
ax.set_xlim(0, 100)
ax.set_xlabel("% of fraud caught when 0.5% of transactions are flagged")
ax.grid(axis="y", visible=False)
ax.set_title("Each step caught more fraud")
subtitle(ax, "Validation year (Nov 2017 – Oct 2018, 2,217 fraud cases)")
save(fig, "1_progress.png")

# ---- data for figures 2-4
X, y, split = load_model_data(("train", "validation", "test"))
is_te = split == "test"
Xg = to_xgb(X[INPUTS_3][is_te])
y_te = y[is_te]
del X
final = joblib.load(MODELS / "final_xgb_avg3.joblib")
scores = {"Final model (trained to Oct 2018)": xgb_score(final, Xg),
          "Same model without the latest year (trained to Oct 2017)": xgb_score(joblib.load(MODELS / "xgb_gpu_avg3.joblib"), Xg)}

# ---- 2. fraud caught vs alert volume on the test year
vol = np.array([0.05, 0.1, 0.25, 0.5, 1, 2, 5])
fig, ax = plt.subplots(figsize=(8, 4.6))
for (name, s), color in zip(scores.items(), [BLUE, ORANGE]):
    order = np.argsort(-s)
    caught = [100 * y_te[order[:int(np.ceil(v / 100 * len(s)))]].sum() / y_te.sum() for v in vol]
    ax.plot(vol, caught, color=color, linewidth=2, marker="o", markersize=5, label=name)
    i = list(vol).index(0.5)
    ax.annotate(f"{caught[i]:.1f}%", (vol[i], caught[i]), textcoords="offset points",
                xytext=(8, -14 if color == ORANGE else 6), color=TEXT, fontsize=9.5, fontweight="bold")
ax.axvline(0.5, color=TEXT2, linewidth=1, linestyle=(0, (3, 3)))
ax.text(0.52, 3, "0.5% of transactions flagged", color=TEXT2, fontsize=8.5)
ax.set_xscale("log")
ax.set_xticks(vol, [f"{v:g}%" for v in vol])
ax.set_ylim(0, 100)
ax.set_xlabel("Share of test transactions flagged for review (log scale)")
ax.set_ylabel("% of fraud caught")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=9)
ax.set_title("Final test: 92.5% of fraud caught at 0.5% alerts")
subtitle(ax, f"Test year (Nov 2018 – Oct 2019, {y_te.sum():,} fraud cases), never used before this run")
save(fig, "2_test_curve.png")

# ---- 3. fraud type by year (channel of fraud transactions)
t = pd.read_parquet(CLEANED / "transactions.parquet", columns=["timestamp", "channel", "is_fraud"])
t = t[t["is_fraud"] == 1]
t["year"] = t["timestamp"].dt.year
share = pd.crosstab(t["year"], t["channel"], normalize="index").loc[2008:] * 100
counts = t["year"].value_counts().sort_index().loc[2008:]
cols = [("online", "Online", BLUE), ("in_person_us", "In person, US", ORANGE), ("in_person_foreign", "In person, abroad", AQUA)]
fig, ax = plt.subplots(figsize=(8.5, 4.4))
bottom = np.zeros(len(share))
for key, label, color in cols:
    ax.bar(share.index, share[key], bottom=bottom, color=color, width=0.75, label=label, edgecolor=SURFACE, linewidth=1.5)
    bottom += share[key].to_numpy()
for x, n in counts.items():
    ax.text(x, 101.5, f"{n:,}", ha="center", va="bottom", color=TEXT2, fontsize=7.5)
ax.set_ylim(0, 108)
ax.set_xticks(share.index, [str(v) for v in share.index], rotation=0, fontsize=8.5)
ax.set_ylabel("% of fraud transactions")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=9)
ax.set_title("Fraud switched from online to abroad in late 2017")
subtitle(ax, "Channel of fraud transactions per year (on top: fraud cases that year; 2019 up to 27 Oct)")
save(fig, "3_fraud_type_shift.png")

# ---- 4. what the final model relies on (XGBoost gain, averaged over the 3 models)
NAMES = {
    "MCC": "Shop type (MCC)", "channel": "Channel (online / US / abroad)", "amount": "Amount",
    "distance_from_home_km": "Distance from home", "first_time_merchant": "First visit to merchant",
    "hour_share": "Unusual hour for this card", "hour": "Hour of day", "amount_vs_usual": "Amount vs card's usual",
    "first_time_mcc": "First use of shop type", "secs_since_prev_tx": "Time since previous transaction",
    "spend_24h_vs_usual": "24 h spend vs usual", "spend_24h": "Spend in last 24 h", "spend_1h": "Spend in last hour",
    "outside_home_state": "Outside home state", "tx_count_24h": "Transactions in last 24 h",
    "errors_24h": "Errors in last 24 h", "credential_errors_24h": "Card-detail errors in last 24 h",
    "has_chip": "Card has chip",
}
gain = pd.DataFrame([m.get_score(importance_type="total_gain") for m in final]).fillna(0).mean()
gain = (100 * gain / gain.sum()).sort_values(ascending=False).head(12)[::-1]
fig, ax = plt.subplots(figsize=(8, 4.8))
bars = ax.barh([NAMES.get(c, c.replace("_", " ")) for c in gain.index], gain.to_numpy(), color=BLUE, height=0.55)
for b, v in zip(bars, gain.to_numpy()):
    ax.text(v + 0.5, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", color=TEXT, fontsize=9)
ax.set_xlabel("Share of the model's total gain (%)")
ax.grid(axis="y", visible=False)
ax.set_title("What the final model relies on")
subtitle(ax, "Top 12 of 25 inputs. Shop type and channel carry most weight; 9 of the 12 are features built here (F1–F10)")
save(fig, "4_feature_importance.png")

# ---- 5. walk-forward: each year scored by a model trained on all earlier years (4_modelling/36_walk_forward)
wf = pd.read_csv(ROOT / "4_modelling" / "outputs" / "walk_forward_all_years.csv")
roll = pd.read_csv(ROOT / "4_modelling" / "outputs" / "walk_forward_last_3_years.csv")
fig, ax = plt.subplots(figsize=(8.5, 4.6))
x = wf["year"].to_numpy()
ax.axvspan(2017.5, 2019.5, color="#f2f2f2", zorder=0)
ax.text(2018.5, 64, "fraud mostly\nabroad", ha="center", color=TEXT2, fontsize=8.5)
ax.plot(x, wf["rule % caught"], color=ORANGE, linewidth=2, marker="o", markersize=5, label="One-line rule")
ax.plot(x, roll["pct_caught"], color=AQUA, linewidth=2, marker="o", markersize=5, linestyle=(0, (4, 2)),
        label="Model trained on the last 3 years only")
ax.errorbar(x, wf["pct_caught"], yerr=[wf["pct_caught"] - wf["low"], wf["high"] - wf["pct_caught"]], color=BLUE,
            linewidth=2, marker="o", markersize=6, capsize=3, label="Model trained on all earlier years (95% range)")
for xi, v in zip(x, wf["pct_caught"]):
    ax.text(xi, v + 3.5, f"{v:.0f}", ha="center", color=TEXT, fontsize=8)
i = list(x).index(2018)
ax.annotate(f"{roll['pct_caught'][i]:.0f}%: no fraud abroad\nin the 3 years before", (2018, roll["pct_caught"][i]),
            xytext=(2015.4, 10), color=TEXT, fontsize=8.5, arrowprops=dict(arrowstyle="-", color=TEXT2, linewidth=0.8))
ax.set_xlim(2007.5, 2019.5)
ax.set_ylim(0, 105)
ax.set_xticks(x, [f"{v - 1}–{str(v)[2:]}" for v in x], fontsize=8.5)
ax.set_xlabel("Test window (Nov – Oct)")
ax.set_ylabel("% of fraud caught at 0.5% alerts")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=9)
ax.set_title("Walk-forward: about 90% of fraud caught in a typical year")
subtitle(ax, "Each year scored by a model trained only on earlier data; median 92%, lowest 72% (2008–09)")
save(fig, "5_walk_forward.png")

# ---- 6. model comparison over the 12 walk-forward windows (4_modelling/37_model_comparison)
cmp = pd.read_csv(ROOT / "4_modelling" / "outputs" / "model_comparison.csv")
g = cmp.groupby("model").agg(caught=("caught", "sum"), fraud=("fraud", "sum"), lo=("pct_caught", "min"), hi=("pct_caught", "max"))
g["pooled"] = 100 * g["caught"] / g["fraud"]
g = g.sort_values("pooled")
fig, ax = plt.subplots(figsize=(8, 4.2))
yy = np.arange(len(g))
ax.hlines(yy, g["lo"], g["hi"], color=GRID, linewidth=6, zorder=1, label="Lowest to highest window")
ax.scatter(g["pooled"], yy, color=BLUE, s=60, zorder=3, label="All 12 windows pooled")
for yi, (v, hi) in enumerate(zip(g["pooled"], g["hi"])):
    ax.text(hi + 1.5, yi, f"{v:.1f}%", va="center", color=TEXT, fontsize=9.5, fontweight="bold")
ax.set_yticks(yy, g.index)
ax.set_xlim(0, 108)
ax.set_xlabel("% of fraud caught at 0.5% alerts")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9)
ax.set_title("XGBoost catches the most fraud in all 12 years")
subtitle(ax, "Same inputs and training rows for every model; walk-forward windows 2008–2019")
save(fig, "6_model_comparison.png")
