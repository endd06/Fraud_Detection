"""Fraud-score demo: pick a test-year transaction, change its inputs, see the score and why.

    pip install -r demo/requirements.txt
    streamlit run demo/app.py

Uses only the files in demo/ (built by demo/build_demo_data.py), not the full dataset.
"""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scoring import explain, load_examples, load_models, load_reference, top_share  # noqa: E402

BLUE, RED, TEXT, TEXT2, GRID = "#257de0", "#ec4647", "#191919", "#666666", "#e6e6e6"
CHANNEL_NAMES = {"online": "Online", "in_person_us": "In person, US", "in_person_foreign": "In person, abroad"}
YES_NO = {"first_time_merchant", "first_time_mcc", "outside_home_state", "has_chip"}


@st.cache_resource
def load():
    return load_models(), load_reference(), load_examples()


models, REF, EX = load()
INPUTS, NAMES = REF["inputs"], REF["names"]
MCCS, CHANNELS = REF["mcc_codes"], REF["channels"]


def readable(col, v):
    if pd.isna(v):
        return "empty (online or abroad)" if col == "distance_from_home_km" else "empty"
    if col == "MCC":
        return str(MCCS[int(v)])
    if col == "channel":
        return CHANNEL_NAMES.get(CHANNELS[int(v)], CHANNELS[int(v)])
    if col in YES_NO or col.startswith("error_"):
        return "yes" if v else "no"
    if col == "secs_since_prev_tx":
        return f"{v / 3600:,.1f} h"
    if col == "hour":
        return f"{int(v):02d}:00"
    if col == "hour_share":
        return f"{100 * v:.0f}% of the card's past transactions"
    if col in ("amount", "spend_24h", "spend_1h"):
        return f"${v:,.2f}"
    if col.endswith("_vs_usual"):
        return f"{v:.1f}×"
    if col == "distance_from_home_km":
        return f"{v:,.0f} km"
    return f"{v:g}"


# ---------------------------------------------------------------- page
st.set_page_config(page_title="Fraud score demo", layout="wide")
st.title("Fraud score demo")
st.caption("The final model of this project (XGBoost, 3 models averaged, trained on data to Oct 2018) scoring real "
           "transactions from the held-out test year (Nov 2018 – Oct 2019, synthetic IBM data). Change any input "
           "to see how the score and the reasons move.")

with st.sidebar:
    st.header("Pick a transaction")
    groups = ["Explained in README: caught fraud", "Explained in README: missed fraud", "Explained in README: false alarm",
              "Caught fraud", "Missed fraud", "False alarm", "Normal"]
    group = st.selectbox("Group (by the model's result at 0.5% alerts)", [g for g in groups if g in set(EX["group"])])
    pool = EX[EX["group"] == group].reset_index(drop=True)
    labels = [f"{r.timestamp} · ${r.amount:,.2f} · {r.city}" for r in pool.itertuples()]
    pick = st.selectbox(f"Transaction ({len(pool)} in this group)", range(len(pool)), format_func=lambda i: labels[i])
    base = pool.iloc[pick]
    st.markdown(f"**tx_id** {int(base.tx_id)}  \n**Really fraud:** {'yes' if base.is_fraud else 'no'}")
    st.caption("Groups are a random sample of the test year (seed 0), plus the three transactions explained in the README.")

row = base.copy()
with st.expander("Change the inputs (what if?)", expanded=False):
    st.caption("Inputs that summarise the card's history (usual amount, 24-hour spend, first visit, unusual hour) are "
               "not recalculated when you change another input: change them directly.")
    c1, c2, c3 = st.columns(3)
    row["amount"] = c1.number_input("Amount ($)", value=float(base.amount), step=10.0)
    row["channel"] = c2.selectbox("Channel", range(len(CHANNELS)), index=int(base.channel),
                                  format_func=lambda i: CHANNEL_NAMES.get(CHANNELS[i], CHANNELS[i]))
    row["MCC"] = c3.selectbox("Shop type (MCC code)", range(len(MCCS)), index=int(base.MCC), format_func=lambda i: str(MCCS[i]))
    c1, c2, c3 = st.columns(3)
    row["hour"] = c1.slider("Hour of day", 0, 23, int(base.hour))
    row["hour_share"] = c2.slider("Share of the card's past transactions at this hour", 0.0, 1.0, float(base.hour_share), 0.01)
    row["first_time_merchant"] = float(c3.checkbox("First visit to this merchant", bool(base.first_time_merchant)))
    c1, c2, c3 = st.columns(3)
    row["amount_vs_usual"] = c1.number_input("Amount vs card's usual (×)", value=float(np.nan_to_num(base.amount_vs_usual, nan=1.0)), step=0.5)
    row["spend_24h_vs_usual"] = c2.number_input("24 h spend vs usual (×)", value=float(np.nan_to_num(base.spend_24h_vs_usual, nan=1.0)), step=0.5)
    empty = c3.checkbox("Distance from home: empty (online or abroad)", bool(pd.isna(base.distance_from_home_km)))
    row["distance_from_home_km"] = np.nan if empty else c3.number_input(
        "Distance from home (km)", value=float(np.nan_to_num(base.distance_from_home_km, nan=10.0)), step=10.0)

score, contrib = explain(models, row, REF)
share = top_share(score, REF)
thr = REF["thresholds"]
cost_level = [k for k in thr if k != "0.5%"][0]

k1, k2, k3, k4 = st.columns(4)
k1.metric("Risk score (log-odds)", f"{score:+.2f}")
k2.metric("Rank in the test year", f"top {share:.3f}%" if share < 1 else f"top {share:.1f}%")
k3.metric(f"Flagged at {cost_level} alerts (cost-based)", "yes" if score >= thr[cost_level] else "no")
k4.metric("Flagged at 0.5% alerts", "yes" if score >= thr["0.5%"] else "no")
if (row[INPUTS].astype(float).fillna(-1) != base[INPUTS].astype(float).fillna(-1)).any():
    st.info(f"Inputs changed. Original score {base.score:+.2f} (top {top_share(base.score, REF):.3f}%).")

left, right = st.columns([3, 2])
with left:
    st.subheader("Why: the inputs that pushed the score most")
    order = np.argsort(-np.abs(contrib[:-1]))[:8]
    other = contrib[:-1].sum() - contrib[order].sum()
    names = [f"{NAMES.get(INPUTS[k], INPUTS[k])} = {readable(INPUTS[k], row[INPUTS[k]])}" for k in order] + ["All other inputs"]
    vals = list(contrib[order]) + [other]
    bars = pd.DataFrame({"input": names, "push": vals, "direction": ["towards fraud" if v > 0 else "away from fraud" for v in vals],
                         "order": range(len(vals))})
    chart = (alt.Chart(bars).mark_bar(cornerRadiusEnd=3, height=18)
             .encode(y=alt.Y("input:N", sort=alt.EncodingSortField("order"), title=None,
                             axis=alt.Axis(labelLimit=330, labelFontSize=12, labelColor=TEXT, ticks=False, domain=False)),
                     x=alt.X("push:Q", title="push on the score (log-odds)",
                             axis=alt.Axis(labelColor=TEXT2, titleColor=TEXT2, gridColor=GRID, domain=False, ticks=False)),
                     color=alt.Color("direction:N", scale=alt.Scale(domain=["towards fraud", "away from fraud"], range=[RED, BLUE]),
                                     legend=None),
                     tooltip=[alt.Tooltip("input:N"), alt.Tooltip("push:Q", format="+.2f")])
             .properties(height=320))
    rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=TEXT2).encode(x="x:Q")
    st.altair_chart(chart + rule, width="stretch")
    st.caption(f"Red pushes towards fraud, blue away from it. Baseline (every transaction starts here, fraud is rare): {contrib[-1]:+.2f}. Baseline + pushes = score. "
               "Computed with XGBoost's TreeSHAP on the CPU (see M18).")
with right:
    st.subheader("The transaction")
    show = pd.DataFrame({"input": [NAMES.get(c, c) for c in INPUTS], "value": [readable(c, row[c]) for c in INPUTS]})
    st.dataframe(show, hide_index=True, width="stretch", height=420)
    st.caption(f"{base.timestamp} in {base.city} ({base.country if isinstance(base.country, str) else 'US'})")

st.divider()
st.caption("Synthetic data: no real customers. Results and limits of the model: see MODEL_CARD.md in the repository.")
