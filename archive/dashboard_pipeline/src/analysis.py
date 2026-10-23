"""Full-data exploratory analysis -> small artifacts consumed by the dashboard.

Reads ``data/processed/*.parquet`` (built by ``ingest.py``) and writes to
``artifacts/``:

* ``cube_*.parquet``   exact aggregates over all 24.4M transactions, keyed by month and
                       transaction type so the dashboard can filter them interactively
* ``sample.parquet``   all fraud + a uniform random sample of legitimate transactions
                       (with a ``weight`` column) for row-level plots (box, scatter, density)
* ``users.parquet`` / ``cards.parquet``  profiles enriched with lifetime behaviour + clusters
* ``stats.json``       overview, data quality, outliers, statistical tests, insights
"""
from __future__ import annotations

import gc
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Works as a script, from any working directory, and in VS Code's Interactive window (no __file__).
SRC = Path(__file__).resolve().parent if "__file__" in globals() else next(
    p / "src" for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "analysis.py").exists())
sys.path.insert(0, str(SRC))

_REQUIRED = {"numpy": "numpy", "pandas": "pandas", "pyarrow": "pyarrow", "scipy": "scipy",
             "statsmodels": "statsmodels", "sklearn": "scikit-learn"}
_missing = [pip for mod, pip in _REQUIRED.items() if importlib.util.find_spec(mod) is None]
if _missing:
    sys.exit(f"Missing packages for {sys.executable}: {', '.join(_missing)}\n"
             f"Install with:\n  \"{sys.executable}\" -m pip install -r \"{SRC.parent / 'requirements.txt'}\"")

os.environ.setdefault("OMP_NUM_THREADS", "8")      # silence sklearn/loky core-count warnings on Windows
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import statsmodels.api as sm
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.seasonal import STL

from mcc import mcc_group, mcc_name

ROOT = SRC.parent
PROC = ROOT / "data" / "processed"
ART = ROOT / "artifacts"
RNG = np.random.default_rng(42)
LEGIT_SAMPLE = 500_000
EPISODE_GAP_DAYS = 30
ERROR_CODES = ["Insufficient Balance", "Bad PIN", "Technical Glitch", "Bad Card Number",
               "Bad CVV", "Bad Expiration", "Bad Zipcode"]
GAP_BINS = [-np.inf, 1 / 60, 10 / 60, 1, 6, 24, 24 * 7, np.inf]
GAP_LABELS = ["< 1 min", "1–10 min", "10–60 min", "1–6 h", "6–24 h", "1–7 days", "> 7 days"]
REL_BINS = [-np.inf, 0, 0.5, 1, 2, 5, 10, np.inf]
REL_LABELS = ["Refund", "< 0.5×", "0.5–1×", "1–2×", "2–5×", "5–10×", "> 10×"]
HOUR_BANDS = {**{h: "Night (00–05)" for h in range(0, 6)}, **{h: "Morning (06–11)" for h in range(6, 12)},
              **{h: "Afternoon (12–17)" for h in range(12, 18)}, **{h: "Evening (18–23)" for h in range(18, 24)}}
LOG_BIN_W = 0.1  # histogram bin width in log10(|amount|)

timer = time.time()


try:
    import psutil
    _PROC = psutil.Process()
except ImportError:  # optional – only used to report memory in the progress log
    _PROC = None


def log(msg: str) -> None:
    mem = f" {_PROC.memory_info().rss / 2**30:5.2f} GB" if _PROC else ""
    print(f"[{time.time() - timer:7.1f}s{mem}] {msg}", flush=True)


def py(x):
    """JSON-safe conversion of numpy scalars."""
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if np.isnan(x) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    return x


# --------------------------------------------------------------------------- load
LOAD_COLS = ["user", "card", "timestamp", "year", "month", "hour", "amount", "use_chip", "merchant_id",
             "merchant_city", "merchant_state", "mcc", "errors", "channel", "is_fraud"]


def load():
    cat_cols = ["use_chip", "merchant_city", "merchant_state", "errors", "channel"]
    table = pq.read_table(PROC / "transactions.parquet", columns=LOAD_COLS, read_dictionary=cat_cols)
    df = table.to_pandas(self_destruct=True, split_blocks=True)  # frees Arrow buffers as columns convert
    del table
    pa.default_memory_pool().release_unused()
    users = pd.read_parquet(PROC / "users.parquet")
    cards = pd.read_parquet(PROC / "cards.parquet")
    return df, users, cards


def engineer(df: pd.DataFrame, users: pd.DataFrame, cards: pd.DataFrame) -> pd.DataFrame:
    # Rows arrive ordered by user, card, time (verified in ingest profiling); enforce it.
    if not (df["timestamp"].diff().dt.total_seconds().fillna(0).ge(0) | df["card"].ne(df["card"].shift())
            | df["user"].ne(df["user"].shift())).all():
        df = df.sort_values(["user", "card", "timestamp"], kind="stable").reset_index(drop=True)
    df["ym"] = ((df["year"] - 1991) * 12 + df["month"] - 1).astype("int16")
    df["dow"] = df["timestamp"].dt.dayofweek.astype("int8")
    df["has_error"] = df["errors"].cat.codes != list(df["errors"].cat.categories).index("")
    df["is_refund"] = df["amount"] < 0

    # Location relative to the cardholder's home state – built from integer category codes, never from
    # 24M-element string arrays (those cost ~3 GB each and exhaust memory on smaller machines).
    home = users.set_index("user")["state"]
    state_codes = df["merchant_state"].cat.codes.to_numpy()
    home_by_user = np.full(int(df["user"].max()) + 1, -2, dtype="int32")  # -2 never matches a state code
    home_by_user[home.index.to_numpy()] = pd.Categorical(home.to_numpy(),
                                                         categories=df["merchant_state"].cat.categories).codes
    same_state = state_codes == home_by_user[df["user"].to_numpy()]
    online = (df["channel"] == "Online").to_numpy()
    foreign = (df["channel"] == "In-person foreign").to_numpy()
    loc = np.where(online, 3, np.where(foreign, 2, np.where(same_state, 0, 1))).astype("int8")
    df["location"] = pd.Categorical.from_codes(loc, categories=["Home state", "Other US state", "Foreign", "Online"])
    del state_codes, same_state, online, foreign, loc

    # Hours since the same card's previous transaction.
    u, c = df["user"].to_numpy(), df["card"].to_numpy()
    t = df["timestamp"].to_numpy().astype("datetime64[m]").astype("int64")
    same = np.r_[False, (u[1:] == u[:-1]) & (c[1:] == c[:-1])]
    gap = np.full(len(df), np.nan, dtype="float32")
    gap[1:] = (t[1:] - t[:-1]) / 60.0
    gap[~same] = np.nan
    df["gap_h"] = gap

    # Integer card key (user*16 + card; cards per user < 16) – lets per-card lookups use plain arrays
    # instead of 24M-row MultiIndex reindexing.
    key = card_key(df["user"].to_numpy(), df["card"].to_numpy())

    # First time this card is used at this merchant.
    merchant_code = pd.factorize(df["merchant_id"].to_numpy())[0].astype("int64")  # < 2^17 merchants
    df["new_merchant"] = ~pd.Series((key.astype("int64") << 20) | merchant_code).duplicated(keep="first").to_numpy()
    del merchant_code

    # Amount relative to the card's typical (median) ticket.
    med_by_key = np.full(key.max() + 1, np.nan, dtype="float32")
    med = pd.Series(df["amount"].to_numpy()).groupby(key).median()
    med_by_key[med.index.to_numpy()] = med.to_numpy()
    card_med = med_by_key[key]
    df["amount_rel"] = np.where(card_med > 0, df["amount"].to_numpy() / card_med, np.nan).astype("float32")
    del card_med

    # Card attributes / anomalies.
    ckey = card_key(cards["user"].to_numpy(), cards["card"].to_numpy())
    expires = np.full(key.max() + 1, np.datetime64("NaT"), dtype="datetime64[ns]")
    expires[ckey] = cards["expires"].to_numpy()
    has_chip = np.ones(key.max() + 1, dtype=bool)
    has_chip[ckey] = cards["has_chip"].to_numpy(dtype=bool)
    df["after_expiry"] = df["timestamp"].to_numpy() > expires[key] + np.timedelta64(31, "D")
    df["chip_on_chipless"] = (df["use_chip"] == "Chip").to_numpy() & ~has_chip[key]

    groups = sorted({mcc_group(m) for m in df["mcc"].unique()})
    group_of_mcc = np.zeros(10_000, dtype="int8")
    for m in df["mcc"].unique():
        group_of_mcc[m] = groups.index(mcc_group(m))
    df["mcc_group"] = pd.Categorical.from_codes(group_of_mcc[df["mcc"].to_numpy()], categories=groups)
    df.drop(columns=["month"], inplace=True)
    return df


def card_key(user: np.ndarray, card: np.ndarray) -> np.ndarray:
    return user.astype("int32") * 16 + card.astype("int32")


# --------------------------------------------------------------------------- quality
def quality(df, users, cards, ingest):
    log("data quality")
    n = len(df)
    raw_nulls = ingest["transactions"]["raw_null_counts"]
    online = int((df["channel"] == "Online").sum())
    foreign = int((df["channel"] == "In-person foreign").sum())
    columns = []
    struct = {
        "Merchant State": ("Structural – blank for every online transaction", online),
        "Zip": ("Structural – blank for online and foreign merchants", online + foreign),
        "Errors?": ("Not missing – blank means the transaction had no error", n - int(df["has_error"].sum())),
    }
    for col, nn in raw_nulls.items():
        note, expected = struct.get(col, ("", 0))
        columns.append({"table": "transactions", "column": col, "nulls": nn, "pct": nn / n,
                        "explained": nn == expected if note else nn == 0, "note": note or "Complete"})
    for tbl, rep, size in [("users", ingest["users"], len(users)), ("cards", ingest["cards"], len(cards))]:
        for col, nn in rep["raw_null_counts"].items():
            note = "Structural – only residents of apartments have a unit number" if col == "Apartment" else (
                "Complete" if nn == 0 else "")
            columns.append({"table": tbl, "column": col, "nulls": nn, "pct": nn / size,
                            "explained": col == "Apartment" or nn == 0, "note": note})

    # Exact-duplicate detection: hash the key columns one at a time (no 24M x 8 copy of the frame).
    h = np.zeros(n, dtype="uint64")
    for c in ["user", "card", "timestamp", "merchant_id", "amount", "mcc", "use_chip", "errors"]:
        col = df[c]
        v = col.cat.codes.to_numpy() if isinstance(col.dtype, pd.CategoricalDtype) else col.to_numpy()
        if v.dtype.kind == "M":
            v = v.view("int64")
        np.multiply(h, np.uint64(1_000_003), out=h)
        np.bitwise_xor(h, pd.util.hash_array(v), out=h)
    hs = pd.Series(h)
    del h
    dup_mask = hs.duplicated(keep=False).to_numpy()
    dup_rows = int(hs.duplicated().sum())
    del hs
    dups = df.loc[dup_mask, ["user", "card", "timestamp", "amount", "merchant_id", "mcc", "use_chip", "is_fraud"]]
    dup_examples = dups.head(6).astype(str).to_dict("records")

    amt = df["amount"].to_numpy()
    pos_mask = amt > 0
    pos = amt[pos_mask].astype("float64")
    fraud_pos = df["is_fraud"].to_numpy()[pos_mask]
    q1, q3 = np.quantile(pos, [0.25, 0.75])
    upper = q3 + 1.5 * (q3 - q1)
    out_iqr = pos > upper
    lpos = np.log10(pos)
    del pos
    med = float(np.median(lpos))
    mad = float(stats.median_abs_deviation(lpos, scale="normal"))
    out_rz = np.abs(lpos - med) > 3.5 * mad
    del lpos
    outliers = {
        "amount_iqr_upper": upper, "amount_iqr_count": int(out_iqr.sum()), "amount_iqr_pct": out_iqr.mean(),
        "amount_iqr_fraud_rate": fraud_pos[out_iqr].mean(), "amount_inlier_fraud_rate": fraud_pos[~out_iqr].mean(),
        "amount_robust_z_count": int(out_rz.sum()), "amount_robust_z_pct": out_rz.mean(),
        "amount_robust_z_bounds": [10 ** (med - 3.5 * mad), 10 ** (med + 3.5 * mad)],
        "amount_robust_z_fraud_rate": fraud_pos[out_rz].mean(),
        "top_amounts": df.nlargest(8, "amount")[["user", "card", "timestamp", "amount", "mcc", "use_chip",
                                                  "is_fraud"]].assign(mcc=lambda d: d["mcc"].map(mcc_name))
        .astype(str).to_dict("records"),
    }
    # User-level outliers (IQR on income, debt, credit limit).
    ulo = {}
    for col in ["yearly_income_person", "total_debt", "per_capita_income_zipcode", "fico_score"]:
        s = users[col]
        a, b = s.quantile([0.25, 0.75])
        lo_, hi_ = a - 1.5 * (b - a), b + 1.5 * (b - a)
        ulo[col] = {"low": lo_, "high": hi_, "n_low": int((s < lo_).sum()), "n_high": int((s > hi_).sum())}
    s = cards["credit_limit"]
    a, b = s.quantile([0.25, 0.75])
    ulo["credit_limit"] = {"low": a - 1.5 * (b - a), "high": b + 1.5 * (b - a),
                           "n_low": int((s < a - 1.5 * (b - a)).sum()), "n_high": int((s > b + 1.5 * (b - a)).sum())}
    outliers["profiles"] = ulo

    label_end = df.loc[df["is_fraud"], "timestamp"].max()
    unl = df["timestamp"] > label_end
    issues = [
        {"issue": f"No fraud labelled after {label_end:%d %b %Y} (label truncation)", "rows": int(unl.sum()),
         "action": "Likely investigation / charge-back lag. Months after the cutoff are excluded from rate KPIs by "
                   "default (toggle in the filter bar) and from time-series statistics."},
        {"issue": "Refunds / reversals (negative amount)", "rows": int(df["is_refund"].sum()),
         "action": "Kept; flagged is_refund. Excluded from spend totals and amount histograms (shown separately)."},
        {"issue": "Zero-amount transactions", "rows": int((df["amount"] == 0).sum()),
         "action": "Kept (likely card verification / pre-auth). Excluded from log-scale charts."},
        {"issue": "Exact duplicate rows (same card, minute, merchant, amount)", "rows": dup_rows,
         "action": "Kept – with minute-level timestamps, repeated identical purchases are plausible (e.g. two coffees)."},
        {"issue": "Chip transaction on a card without a chip", "rows": int(df["chip_on_chipless"].sum()),
         "action": "Kept; flagged. Synthetic-data inconsistency between card and transaction tables."},
        {"issue": "Transaction > 1 month after card expiry", "rows": int(df["after_expiry"].sum()),
         "action": "Kept; flagged. Cards table holds the *current* card – expiry reflects re-issue, not the historic card."},
        {"issue": "'Chip' transaction at an ONLINE merchant", "rows": int(((df["use_chip"] == "Chip")
                                                                           & (df["channel"] == "Online")).sum()),
         "action": "Kept; channel derived from merchant (Online) not from entry mode."},
        {"issue": "Merchant State holds country names for foreign merchants", "rows": foreign,
         "action": "Derived channel = In-person foreign; foreign rows excluded from the US state map."},
        {"issue": "Card on Dark Web is 'No' for all 6,146 cards", "rows": len(cards),
         "action": "Zero-variance column dropped from analysis."},
        {"issue": "Users with yearly income ≤ $1,000 or zip per-capita income = 0",
         "rows": int((users["yearly_income_person"] <= 1000).sum() + (users["per_capita_income_zipcode"] == 0).sum()),
         "action": "Kept; flagged as implausible in profile charts (synthetic generator artefact)."},
        {"issue": "Cards with $0 credit limit", "rows": int((cards["credit_limit"] == 0).sum()),
         "action": "Kept – prepaid/debit products can legitimately have no credit line."},
        {"issue": "User0_credit_card_transactions.csv duplicates User 0 in the main file",
         "rows": ingest["user0_file"]["rows"],
         "action": "Verified identical (19,963 rows); excluded to avoid double counting."},
    ]
    cleaning_log = [
        "Amount: stripped '$' and parsed to float32 (0 unparsable values).",
        "Time 'HH:MM' + Year/Month/Day combined into a timestamp (0 invalid dates).",
        "Is Fraud? Yes/No -> boolean; Errors? comma list -> has_error + 7 one-hot error codes.",
        "Channel derived from merchant city/state: Online, In-person US, In-person foreign.",
        "Location derived vs cardholder home state: Home state, Other US state, Foreign, Online.",
        "Behavioural features per card: hours since previous transaction, first use at merchant, amount ÷ card median.",
        "Money columns in users/cards ('$12,345') parsed to numbers; Card Number & CVV dropped (sensitive, no signal).",
        "MCC codes mapped to ISO 18245 names and 8 broad merchant groups.",
        "No rows were deleted; anomalies are flagged rather than dropped so totals reconcile with the source.",
    ]
    completeness = 1 - sum(c["nulls"] for c in columns if not c["explained"]) / (n * 15)
    return {"columns": columns, "duplicates": {"rows": dup_rows, "rows_in_dup_groups": int(dup_mask.sum()),
                                               "fraud_among_dups": int(dups["is_fraud"].sum()),
                                               "examples": dup_examples},
            "outliers": outliers, "issues": issues, "cleaning_log": cleaning_log,
            "effective_completeness": completeness}


# --------------------------------------------------------------------------- cubes
def _flag_cat(flag: pd.Series, yes: str, no: str) -> pd.Categorical:
    """Boolean -> two-level categorical without materialising a string array."""
    return pd.Categorical.from_codes(np.where(flag.to_numpy(), 0, 1).astype("int8"), categories=[yes, no])


def cubes(df: pd.DataFrame) -> dict:
    """Exact aggregates. Every cube carries the dashboard's global filter dimensions:
    period (ym or year + ``lab``), use_chip, location and merchant group (via mcc in the main cube)."""
    log("cubes")
    ART.mkdir(exist_ok=True)
    df["_spend"] = df["amount"].clip(lower=0)
    label_end = df.loc[df["is_fraud"], "timestamp"].max()
    df["lab"] = df["ym"] <= (label_end.year - 1991) * 12 + label_end.month - 1
    obs = dict(observed=True, sort=False)
    F = ["year", "lab", "use_chip", "location", "mcc_group"]  # global filter keys at year grain

    def save(g: pd.DataFrame, name: str) -> None:
        g.to_parquet(ART / f"cube_{name}.parquet", index=False)
        log(f"  {name:<10} {len(g):>9,} rows")

    save(df.groupby(["ym", "use_chip", "location", "mcc", "has_error", "is_fraud"], **obs)
         .agg(n=("amount", "size"), spend=("_spend", "sum"), refunds=("is_refund", "sum")).reset_index(), "main")

    save(df.groupby(F + ["dow", "hour", "is_fraud"], **obs)
         .agg(n=("amount", "size"), spend=("_spend", "sum")).reset_index(), "time")

    a = np.abs(df["amount"].to_numpy().astype("float64"))
    with np.errstate(divide="ignore"):
        abin = np.floor(np.log10(a) / LOG_BIN_W)
    abin[a <= 0] = -999
    df["_abin"] = abin.astype("int16")
    del a, abin
    save(df.groupby(F + ["is_refund", "_abin", "is_fraud"], **obs).size().rename("n").reset_index()
         .rename(columns={"_abin": "abin"}), "amount")

    err = df.loc[df["has_error"], F + ["errors", "is_fraud"]]
    rows = []
    for code in ERROR_CODES:
        part = err[err["errors"].isin([c for c in err["errors"].cat.categories if code in c])]
        g = part.groupby(F + ["is_fraud"], **obs).size().rename("n").reset_index()
        g["error"] = code
        rows.append(g)
    save(pd.concat(rows, ignore_index=True), "errors")

    geo_cols = F + ["merchant_state", "is_fraud", "_spend"]
    st = (df.loc[df["location"].isin(["Home state", "Other US state"]).to_numpy(), geo_cols]
          .groupby(F + ["merchant_state", "is_fraud"], **obs)
          .agg(n=("_spend", "size"), spend=("_spend", "sum")).reset_index())
    st["merchant_state"] = st["merchant_state"].astype(str)
    save(st, "state")
    fr = (df.loc[(df["location"] == "Foreign").to_numpy(), geo_cols].groupby(F + ["merchant_state", "is_fraud"], **obs)
          .agg(n=("_spend", "size"), spend=("_spend", "sum")).reset_index())
    fr["merchant_state"] = fr["merchant_state"].astype(str)
    save(fr, "foreign")

    save(df.groupby(["year", "lab", "user", "card", "use_chip", "location", "is_fraud"], **obs)
         .agg(n=("amount", "size"), spend=("_spend", "sum")).reset_index(), "card")

    df["_gap"] = pd.cut(df["gap_h"], GAP_BINS, labels=GAP_LABELS, right=False).cat.add_categories(
        ["First transaction"]).fillna("First transaction")
    df["_rel"] = pd.cut(df["amount_rel"].fillna(1), REL_BINS, labels=REL_LABELS, right=False)
    df["_novel"] = _flag_cat(df["new_merchant"], "First visit", "Repeat merchant")
    bands = list(dict.fromkeys(HOUR_BANDS.values()))
    band_of_hour = np.array([bands.index(HOUR_BANDS[h]) for h in range(24)], dtype="int8")
    df["_band"] = pd.Categorical.from_codes(band_of_hour[df["hour"].to_numpy()], categories=bands)
    df["_err"] = _flag_cat(df["has_error"], "Had an error", "No error")
    feats = {"Time since card's previous transaction": "_gap", "Amount vs card's median": "_rel",
             "Merchant novelty": "_novel", "Location vs home state": "location", "Time of day": "_band",
             "Authorisation errors": "_err"}
    parts = []
    for name, col in feats.items():
        keys = F + ([col] if col != "location" else []) + ["is_fraud"]
        g = df.groupby(keys, **obs).size().rename("n").reset_index()
        g["bucket"] = (g[col] if col != "location" else g["location"]).astype(str)
        if col != "location":
            g = g.drop(columns=col)
        g["feature"] = name
        parts.append(g)
    save(pd.concat(parts, ignore_index=True), "behaviour")
    df.drop(columns=["_abin", "_gap", "_rel", "_novel", "_band", "_err"], inplace=True)
    order = {"Time since card's previous transaction": GAP_LABELS + ["First transaction"],
             "Amount vs card's median": REL_LABELS, "Merchant novelty": ["First visit", "Repeat merchant"],
             "Location vs home state": ["Home state", "Other US state", "Foreign", "Online"],
             "Time of day": ["Night (00–05)", "Morning (06–11)", "Afternoon (12–17)", "Evening (18–23)"],
             "Authorisation errors": ["Had an error", "No error"]}
    return {"behaviour_order": order, "label_end": label_end.isoformat(),
            "label_end_ym": int((label_end.year - 1991) * 12 + label_end.month - 1)}


# --------------------------------------------------------------------------- episodes
def fraud_episodes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    log("fraud episodes")
    f = df.loc[df["is_fraud"], ["user", "card", "timestamp", "amount", "channel", "location", "merchant_id",
                                "mcc", "use_chip", "new_merchant", "gap_h"]].copy()
    new_card = f["user"].ne(f["user"].shift()) | f["card"].ne(f["card"].shift())
    long_gap = f["timestamp"].diff().dt.total_seconds().div(86400).gt(EPISODE_GAP_DAYS)
    f["episode"] = (new_card | long_gap).cumsum()
    ep = f.groupby("episode").agg(
        user=("user", "first"), card=("card", "first"), start=("timestamp", "min"), end=("timestamp", "max"),
        n=("amount", "size"), amount=("amount", lambda s: s.clip(lower=0).sum()),
        merchants=("merchant_id", "nunique"), online_share=("channel", lambda s: (s == "Online").mean()),
        foreign_share=("channel", lambda s: (s == "In-person foreign").mean()),
        new_merchant_share=("new_merchant", "mean"))
    ep["duration_days"] = (ep["end"] - ep["start"]).dt.total_seconds() / 86400
    # Legit activity on the card during the episode window. Rows are sorted by (user, card, time), so a
    # composite (card key, minute) integer is sorted too and each window is two binary searches.
    t0 = np.datetime64("1990-01-01", "m")
    minutes = (df["timestamp"].to_numpy().astype("datetime64[m]") - t0).astype("int64")
    comp = (card_key(df["user"].to_numpy(), df["card"].to_numpy()).astype("int64") << 25) | minutes
    legit = comp[~df["is_fraud"].to_numpy()]
    del minutes, comp
    ek = card_key(ep["user"].to_numpy(), ep["card"].to_numpy()).astype("int64") << 25
    lo = ek | (ep["start"].to_numpy().astype("datetime64[m]") - t0).astype("int64")
    hi = ek | (ep["end"].to_numpy().astype("datetime64[m]") - t0).astype("int64")
    ep["legit_during"] = np.searchsorted(legit, hi, side="right") - np.searchsorted(legit, lo, side="left")
    del legit
    ep.reset_index().to_parquet(ART / "fraud_episodes.parquet", index=False)
    summary = {
        "episodes": len(ep), "cards": int(ep.groupby(["user", "card"]).ngroups),
        "users": int(ep["user"].nunique()),
        "tx_per_episode_median": ep["n"].median(), "tx_per_episode_mean": ep["n"].mean(),
        "tx_per_episode_p90": ep["n"].quantile(0.9),
        "duration_days_median": ep["duration_days"].median(), "duration_days_p90": ep["duration_days"].quantile(0.9),
        "amount_median": ep["amount"].median(), "amount_mean": ep["amount"].mean(),
        "share_single_tx": (ep["n"] == 1).mean(), "legit_during_median": ep["legit_during"].median(),
        "share_with_legit_during": (ep["legit_during"] > 0).mean(),
        "merchants_per_episode_median": ep["merchants"].median(),
        "fraud_new_merchant_share": f["new_merchant"].mean(),
        "fraud_gap_median_h": f["gap_h"].median(),
        "repeat_victim_cards": int((ep.groupby(["user", "card"]).size() > 1).sum()),
    }
    return ep, summary


# --------------------------------------------------------------------------- sample
def make_sample(df: pd.DataFrame, users: pd.DataFrame) -> pd.DataFrame:
    log("sample")
    fraud_idx = np.flatnonzero(df["is_fraud"].to_numpy())
    legit_idx = np.flatnonzero(~df["is_fraud"].to_numpy())
    pick = RNG.choice(legit_idx, size=LEGIT_SAMPLE, replace=False)
    idx = np.sort(np.r_[fraud_idx, pick])
    cols = ["user", "card", "timestamp", "ym", "year", "hour", "dow", "amount", "use_chip", "location", "mcc",
            "mcc_group", "has_error", "gap_h", "new_merchant", "amount_rel", "is_fraud", "channel", "lab"]
    s = df.iloc[idx][cols].copy()
    s["weight"] = np.where(s["is_fraud"], 1.0, len(legit_idx) / LEGIT_SAMPLE).astype("float32")
    s = s.merge(users[["user", "current_age", "gender", "yearly_income_person", "fico_score"]], on="user",
                how="left")
    s["mcc_name"] = s["mcc"].map(mcc_name)
    s.to_parquet(ART / "sample.parquet", index=False)
    return s


# --------------------------------------------------------------------------- tests
def cramers_v(ct: pd.DataFrame) -> tuple[float, float, float]:
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    n = ct.to_numpy().sum()
    k = min(ct.shape) - 1
    return chi2, p, float(np.sqrt(chi2 / (n * k)))


def tests(df: pd.DataFrame, s: pd.DataFrame) -> dict:
    log("statistical tests")
    out = {"association": [], "amount": {}, "logit": [], "corr": {}}
    base = df["is_fraud"].mean()
    tmp = {"Transaction type": df["use_chip"], "Location vs home": df["location"], "Merchant group": df["mcc_group"],
           "Had an error": df["has_error"], "First visit to merchant": df["new_merchant"],
           "Hour of day": df["hour"], "Day of week": df["dow"],
           "Time since previous tx": pd.cut(df["gap_h"], GAP_BINS, labels=GAP_LABELS, right=False)}
    for name, col in tmp.items():
        # Same contingency table as pd.crosstab (NaN keys dropped) but far lighter on 24M rows.
        ct = (pd.DataFrame({"k": col.to_numpy(), "f": df["is_fraud"].to_numpy()})
              .groupby(["k", "f"], observed=True).size().unstack(fill_value=0))
        ct.index.name = None
        chi2, p, v = cramers_v(ct)
        rates = ct[True] / ct.sum(axis=1)
        out["association"].append({
            "feature": name, "chi2": chi2, "dof": (ct.shape[0] - 1), "p": p, "cramers_v": v,
            "max_lift": rates.max() / base, "max_lift_level": str(rates.idxmax()),
            "min_lift": rates.min() / base, "min_lift_level": str(rates.idxmin())})
    out["association"].sort(key=lambda r: -r["cramers_v"])

    fa = df.loc[df["is_fraud"] & (df["amount"] > 0), "amount"].astype(float)
    la = s.loc[~s["is_fraud"] & (s["amount"] > 0), "amount"].astype(float)
    u, p = stats.mannwhitneyu(fa, la, alternative="two-sided")
    ks, kp = stats.ks_2samp(fa, la)
    out["amount"] = {"fraud_median": fa.median(), "legit_median": la.median(), "fraud_mean": fa.mean(),
                     "legit_mean": la.mean(), "mw_u": u, "mw_p": p,
                     "rank_biserial": 1 - 2 * u / (len(fa) * len(la)), "ks": ks, "ks_p": kp,
                     "fraud_p90": fa.quantile(0.9), "legit_p90": la.quantile(0.9),
                     "skew_all": float(stats.skew(np.log10(la))), "skew_raw": float(stats.skew(la)),
                     "kurtosis_raw": float(stats.kurtosis(la))}

    # Multivariate logistic regression on the stratified sample (frequency weights restore the base rate).
    X = pd.DataFrame({
        "log10(amount)": np.log10(s["amount"].abs().clip(lower=0.01)),
        "Refund": (s["amount"] < 0).astype(float),
        "Online": (s["location"] == "Online").astype(float),
        "Foreign": (s["location"] == "Foreign").astype(float),
        "Other US state": (s["location"] == "Other US state").astype(float),
        "Swipe (vs chip)": (s["use_chip"] == "Swipe").astype(float),
        "First visit to merchant": s["new_merchant"].astype(float),
        "Had an error": s["has_error"].astype(float),
        "< 10 min since prev tx": (s["gap_h"] < 1 / 6).astype(float),
        "Night (00–05)": s["hour"].lt(6).astype(float),
        "Amount > 5× card median": (s["amount_rel"] > 5).astype(float),
    })
    X = sm.add_constant(X)
    y = s["is_fraud"].astype(float)
    model = sm.GLM(y, X, family=sm.families.Binomial(), freq_weights=s["weight"]).fit()
    ci = model.conf_int()
    for k in X.columns[1:]:
        out["logit"].append({"feature": k, "odds_ratio": float(np.exp(model.params[k])),
                             "ci_low": float(np.exp(ci.loc[k, 0])), "ci_high": float(np.exp(ci.loc[k, 1])),
                             "p": float(model.pvalues[k])})
    out["logit"].sort(key=lambda r: -abs(np.log(r["odds_ratio"])))
    # Unweighted sample is case-control: ORs are unbiased in that design; report pseudo-R2 from weighted fit.
    out["logit_pseudo_r2"] = float(1 - model.deviance / model.null_deviance)

    num = pd.DataFrame({
        "Amount": s["amount"], "log Amount": np.log10(s["amount"].abs().clip(lower=0.01)), "Hour": s["hour"],
        "Day of week": s["dow"], "Hours since prev tx": s["gap_h"], "Amount ÷ card median": s["amount_rel"],
        "First visit": s["new_merchant"].astype(int), "Had error": s["has_error"].astype(int),
        "Online": (s["location"] == "Online").astype(int), "Foreign": (s["location"] == "Foreign").astype(int),
        "Cardholder age": s["current_age"], "Yearly income": s["yearly_income_person"], "FICO": s["fico_score"],
        "Is fraud": s["is_fraud"].astype(int)})
    # Correlations on the legit-only sample (representative), plus point-biserial with fraud on the full sample.
    legit = num[s["is_fraud"].eq(False).to_numpy()].drop(columns="Is fraud")
    out["corr"]["spearman_legit"] = legit.corr("spearman").round(4).to_dict()
    out["corr"]["labels"] = list(legit.columns)
    return out


# --------------------------------------------------------------------------- time series
def time_series(df: pd.DataFrame) -> dict:
    log("time series")
    m = df.groupby("ym").agg(n=("amount", "size"), fraud=("is_fraud", "sum")).reset_index()
    cards_active = df[["ym", "user", "card"]].drop_duplicates().groupby("ym").size()
    m["active_cards"] = m["ym"].map(cards_active)
    m["date"] = pd.to_datetime({"year": 1991 + m["ym"] // 12, "month": m["ym"] % 12 + 1, "day": 1})
    label_end = df.loc[df["is_fraud"], "timestamp"].max()
    win_end = (label_end + pd.offsets.MonthBegin(1)).normalize()
    m["labelled"] = m["date"] < win_end
    m.to_parquet(ART / "monthly.parquet", index=False)
    w = m[(m["date"] >= "2005-01-01") & (m["date"] < win_end)].set_index("date")
    res = STL(np.log(w["n"]), period=12, robust=True).fit()
    strength_seas = max(0.0, 1 - np.var(res.resid) / np.var(res.seasonal + res.resid))
    strength_trend = max(0.0, 1 - np.var(res.resid) / np.var(res.trend + res.resid))
    seas = pd.Series(res.seasonal.to_numpy(), index=w.index.month).groupby(level=0).mean()
    stl = pd.DataFrame({"date": w.index, "observed": w["n"].to_numpy(), "trend": np.exp(res.trend.to_numpy()),
                        "seasonal": res.seasonal.to_numpy(), "resid": res.resid.to_numpy()})
    stl.to_parquet(ART / "stl.parquet", index=False)
    per_card = m.assign(tx_per_card=m["n"] / m["active_cards"])
    yr = df.groupby("year").agg(n=("amount", "size"), fraud=("is_fraud", "sum"))
    yr = yr[(yr.index >= 2005) & (yr.index <= label_end.year - 1)]
    rate = yr["fraud"] / yr["n"]
    # Mann-Kendall-style monotonic trend check on yearly fraud rate.
    tau, tau_p = stats.kendalltau(rate.index, rate.to_numpy())
    # Over-dispersion of monthly fraud counts relative to Poisson (bursts).
    mm = m[(m["date"] >= "2005-01-01") & (m["date"] < win_end)]
    exp_ = mm["n"] * (mm["fraud"].sum() / mm["n"].sum())
    dispersion = float(((mm["fraud"] - exp_) ** 2 / exp_).sum() / (len(mm) - 1))
    return {"label_end": label_end.isoformat(), "unlabelled_months": int((~m["labelled"]).sum()),
            "unlabelled_tx": int(m.loc[~m["labelled"], "n"].sum()),
            "window_label": f"Jan 2005 – {label_end:%b %Y}",
            "seasonal_amplitude": float(np.expm1(seas.drop(2)).abs().max()),
            "feb_effect": float(np.expm1(seas.loc[2])),
            "stl_seasonal_strength": strength_seas, "stl_trend_strength": strength_trend,
            "seasonal_by_month": {int(k): float(np.expm1(v)) for k, v in seas.items()},
            "tx_per_active_card_2019": float(per_card.loc[per_card["date"].dt.year == 2019, "tx_per_card"].mean()),
            "fraud_rate_kendall_tau": tau, "fraud_rate_kendall_p": tau_p,
            "monthly_fraud_dispersion": dispersion,
            "zero_fraud_months": int((mm["fraud"] == 0).sum()), "months_window": len(mm),
            "peak_fraud_month": mm.loc[mm["fraud"].idxmax(), "date"].strftime("%b %Y"),
            "peak_fraud_count": int(mm["fraud"].max())}


# --------------------------------------------------------------------------- profiles
def profiles(df: pd.DataFrame, users: pd.DataFrame, cards: pd.DataFrame) -> dict:
    log("profiles + clustering")
    ug = df.groupby("user").agg(
        tx=("amount", "size"), spend=("_spend", "sum"), fraud_tx=("is_fraud", "sum"),
        online_share=("location", lambda s: (s == "Online").mean()),
        travel_share=("location", lambda s: s.isin(["Other US state", "Foreign"]).mean()),
        avg_ticket=("_spend", "mean"), error_rate=("has_error", "mean"),
        first=("timestamp", "min"), last=("timestamp", "max"))
    ug["years_active"] = (ug["last"] - ug["first"]).dt.days / 365.25
    ug["tx_per_year"] = ug["tx"] / ug["years_active"].clip(lower=0.25)
    ug["victim"] = ug["fraud_tx"] > 0
    u = users.merge(ug.reset_index(), on="user", how="left")
    u["fraud_rate"] = u["fraud_tx"] / u["tx"]
    u["age_band"] = pd.cut(u["current_age"], [17, 29, 39, 49, 59, 69, 120],
                           labels=["18–29", "30–39", "40–49", "50–59", "60–69", "70+"])
    u["income_band"] = pd.qcut(u["yearly_income_person"], 5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
    u["fico_band"] = pd.cut(u["fico_score"], [0, 579, 669, 739, 799, 850],
                            labels=["Poor <580", "Fair 580–669", "Good 670–739", "Very good 740–799",
                                    "Exceptional 800+"])
    u["debt_to_income"] = u["total_debt"] / u["yearly_income_person"].clip(lower=1000)
    feats = pd.DataFrame({"log_spend_per_year": np.log1p(u["spend"] / u["years_active"].clip(lower=0.25)),
                          "log_tx_per_year": np.log1p(u["tx_per_year"]), "online_share": u["online_share"],
                          "travel_share": u["travel_share"], "log_avg_ticket": np.log1p(u["avg_ticket"]),
                          "age": u["current_age"], "log_income": np.log1p(u["yearly_income_person"])})
    Z = StandardScaler().fit_transform(feats.fillna(feats.median()))
    sil = {}
    from sklearn.metrics import silhouette_score
    for k in range(3, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Z)
        sil[k] = float(silhouette_score(Z, km.labels_))
    k = max(sil, key=sil.get)  # best silhouette (3 – also the cap for a CVD-safe scatter palette)
    km = KMeans(n_clusters=k, n_init=20, random_state=42).fit(Z)
    u["cluster_id"] = km.labels_
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42).fit(Z)
    u[["pc1", "pc2"]] = pca.transform(Z)
    res_pca = {"explained": [float(v) for v in pca.explained_variance_ratio_],
               "loadings": {f: [float(pca.components_[0, i]), float(pca.components_[1, i])]
                            for i, f in enumerate(feats.columns)}}
    cent = pd.DataFrame(km.cluster_centers_, columns=feats.columns)
    names = {}
    for i, r in cent.iterrows():
        traits = []
        if r["age"] > 0.8:
            traits.append("Older")
        elif r["age"] < -0.6:
            traits.append("Younger")
        if r["log_income"] > 0.6:
            traits.append("affluent")
        if r["log_tx_per_year"] > 0.6:
            traits.append("high-frequency")
        elif r["log_tx_per_year"] < -0.6:
            traits.append("low-frequency")
        if r["online_share"] > 0.6:
            traits.append("online-heavy")
        if r["travel_share"] > 0.6:
            traits.append("travellers")
        if r["log_avg_ticket"] > 0.6:
            traits.append("big-ticket")
        names[i] = (" ".join(traits) or "Mainstream").capitalize() + " spenders" if traits else "Mainstream spenders"
    # Guarantee unique names.
    seen = {}
    for i in names:
        seen[names[i]] = seen.get(names[i], 0) + 1
        if seen[names[i]] > 1:
            names[i] = f"{names[i]} ({seen[names[i]]})"
    u["cluster"] = u["cluster_id"].map(names)
    u.drop(columns=["person", "address", "apartment"]).to_parquet(ART / "users.parquet", index=False)

    cg = df.groupby(["user", "card"]).agg(tx=("amount", "size"), fraud_tx=("is_fraud", "sum"),
                                          spend=("_spend", "sum")).reset_index()
    c = cards.merge(cg, on=["user", "card"], how="left")
    c["pin_age_years"] = 2020 - c["year_pin_last_changed"]
    c["account_age_years"] = (pd.Timestamp("2020-02-29") - c["acct_open_date"]).dt.days / 365.25
    c["victim"] = c["fraud_tx"] > 0
    c.drop(columns=["card_on_dark_web"]).to_parquet(ART / "cards.parquet", index=False)

    # Tests: are victims different?
    res = {"silhouette": sil, "k": int(k), "pca": res_pca, "clusters": {},
           "centroids": {names[i]: {c: float(v) for c, v in r.items()} for i, r in cent.iterrows()}}
    for col in ["current_age", "yearly_income_person", "fico_score", "total_debt", "num_credit_cards", "tx_per_year",
                "online_share", "travel_share", "avg_ticket"]:
        a, b = u.loc[u["victim"], col].dropna(), u.loc[~u["victim"], col].dropna()
        uu, p = stats.mannwhitneyu(a, b)
        res.setdefault("victim_vs_not", []).append({"feature": col, "victim_median": a.median(),
                                                    "other_median": b.median(), "p": p,
                                                    "rank_biserial": 1 - 2 * uu / (len(a) * len(b))})
    for col in ["card_brand", "card_type", "has_chip"]:
        ct = pd.crosstab(c[col], c["victim"])
        chi2, p, v = cramers_v(ct)
        res.setdefault("card_assoc", []).append({"feature": col, "chi2": chi2, "p": p, "cramers_v": v,
                                                 "victim_share": {str(k): v for k, v in (ct[True] / ct.sum(axis=1)).items()}})
    rho, p = stats.spearmanr(u["tx_per_year"], u["fraud_tx"])
    res["exposure_spearman"] = {"rho": rho, "p": p}
    rho2, p2 = stats.spearmanr(c["tx"], c["fraud_tx"])
    res["card_exposure_spearman"] = {"rho": rho2, "p": p2}
    gender = pd.crosstab(u["gender"], u["victim"])
    chi2, p, v = cramers_v(gender)
    res["gender"] = {"p": p, "cramers_v": v, "victim_share": {str(k): v for k, v in (gender[True] / gender.sum(axis=1)).items()}}
    for cid, g in u.groupby("cluster"):
        res["clusters"][cid] = {"users": len(g), "victim_share": g["victim"].mean(),
                                "fraud_rate": g["fraud_tx"].sum() / g["tx"].sum(), "median_age": g["current_age"].median(),
                                "median_income": g["yearly_income_person"].median(),
                                "online_share": g["online_share"].median(), "travel_share": g["travel_share"].median(),
                                "tx_per_year": g["tx_per_year"].median(), "avg_ticket": g["avg_ticket"].median()}
    res["users_victim_share"] = u["victim"].mean()
    res["cards_victim_share"] = c["victim"].mean()
    return res


# --------------------------------------------------------------------------- overview
def overview(df: pd.DataFrame, users, cards) -> dict:
    log("overview")
    rows = []
    for c in ["amount", "hour", "gap_h", "amount_rel"]:  # one column at a time keeps memory flat
        v = df[c].astype("float64")
        d = v.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99])
        smp = v.dropna().sample(2_000_000, random_state=1)
        d["skew"], d["kurtosis"] = stats.skew(smp), stats.kurtosis(smp)
        rows.append(d.rename(c))
        del v, smp
    desc = pd.DataFrame(rows)
    desc["cv"] = desc["std"] / desc["mean"].abs()
    fraud = df["is_fraud"]
    spend = df["_spend"]
    cat_summary = []
    for col in ["use_chip", "channel", "location", "mcc_group", "errors", "merchant_state", "merchant_city"]:
        vc = df[col].value_counts()
        vc = vc[vc > 0]
        cat_summary.append({"column": col, "unique": int(len(vc)), "top": str(vc.index[0]),
                            "top_share": vc.iloc[0] / len(df)})
    cat_summary.append({"column": "mcc", "unique": int(df["mcc"].nunique()),
                        "top": mcc_name(df["mcc"].mode()[0]), "top_share": float((df["mcc"] == df["mcc"].mode()[0]).mean())})
    cat_summary.append({"column": "merchant_id", "unique": int(df["merchant_id"].nunique()), "top": "",
                        "top_share": float(df["merchant_id"].value_counts(normalize=True).iloc[0])})
    # Stored columns (some are not loaded into memory) followed by the engineered ones, in their pandas dtypes.
    stored = pq.read_schema(PROC / "transactions.parquet").empty_table().to_pandas().dtypes
    stored = stored.astype(str).replace({"object": "category", "datetime64[ns]": "datetime64[ns]"})
    stored[["use_chip", "merchant_city", "merchant_state", "errors", "channel"]] = "category"
    schema = [{"column": c, "dtype": str(df[c].dtype) if c in df else t} for c, t in stored.items()] + \
             [{"column": c, "dtype": str(t)} for c, t in df.dtypes.items() if c not in stored and not c.startswith("_")]
    return {
        "rows": len(df), "users": int(df["user"].nunique()), "cards": int(df.groupby(["user", "card"]).ngroups),
        "merchants": int(df["merchant_id"].nunique()), "mccs": int(df["mcc"].nunique()),
        "start": df["timestamp"].min().isoformat(), "end": df["timestamp"].max().isoformat(),
        "fraud_tx": int(fraud.sum()), "fraud_rate": fraud.mean(),
        "spend": float(spend.sum()), "fraud_spend": float(spend[fraud].sum()),
        "fraud_spend_share": float(spend[fraud].sum() / spend.sum()),
        "avg_ticket_fraud": float(spend[fraud & (df["amount"] > 0)].mean()),
        "avg_ticket_legit": float(spend[~fraud & (df["amount"] > 0)].mean()),
        "error_rate": float(df["has_error"].mean()), "refund_rate": float(df["is_refund"].mean()),
        "numeric_describe": desc.reset_index().rename(columns={"index": "column"}).to_dict("records"),
        "categorical_summary": cat_summary, "schema": schema,
        "raw_shapes": {"transactions": [len(df), 15], "users": [len(users), 18], "cards": [len(cards), 13]},
    }


# --------------------------------------------------------------------------- insights
def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def insights(S: dict, df: pd.DataFrame) -> list[dict]:
    log("insights")
    o, t, ts, ep, pr, q = S["overview"], S["tests"], S["time_series"], S["episodes"], S["profiles"], S["quality"]
    base = df["is_fraud"].mean()
    spend_l = df["amount"].clip(lower=0)
    fraud_spend = float(spend_l[df["is_fraud"]].sum())
    loc = df.groupby("location", observed=True)["is_fraud"].agg(["mean", "sum", "size"])
    mcc = df.groupby("mcc")["is_fraud"].agg(["mean", "sum", "size"])
    mcc = mcc[mcc["size"] >= 5000].sort_values("mean", ascending=False)
    top_mcc = mcc.head(3)
    g_h, g_f = df["gap_h"].to_numpy(), df["is_fraud"].to_numpy()
    has_prev = ~np.isnan(g_h)
    fast = has_prev & (g_h < 1 / 6)
    gap = {True: g_f[fast].mean(), False: g_f[has_prev & ~fast].mean()}
    nm = df.groupby("new_merchant")["is_fraud"].mean()
    online_fraud_share = loc.loc["Online", "sum"] / loc["sum"].sum()
    foreign_fraud_share = loc.loc["Foreign", "sum"] / loc["sum"].sum()
    ems = df.loc[df["has_error"]].groupby("is_fraud").size()
    err_rate = df.groupby("has_error")["is_fraud"].mean()
    hr = df.groupby("hour")["is_fraud"].mean()
    a = t["amount"]
    lab = df["timestamp"] <= pd.Timestamp(ts["label_end"])
    inp = df["location"].ne("Online") & lab
    pre = inp & df["year"].between(2010, 2014)
    post = inp & df["year"].ge(2015)
    chip_pre, chip_post = df.loc[pre, "is_fraud"].mean(), df.loc[post, "is_fraud"].mean()
    dom_pre = df.loc[pre & df["location"].ne("Foreign"), "is_fraud"].mean()
    dom_post = df.loc[post & df["location"].ne("Foreign"), "is_fraud"].mean()
    for_post_chip = df.loc[post & df["location"].eq("Foreign") & df["use_chip"].eq("Chip"), "is_fraud"].mean()
    chip_share_post = df.loc[post, "use_chip"].eq("Chip").mean()
    users = pd.read_parquet(ART / "users.parquet")
    ab = users.groupby("age_band", observed=True)[["fraud_tx", "tx"]].sum()
    ab_rate = ab["fraud_tx"] / ab["tx"]
    vv = {r["feature"]: r for r in pr["victim_vs_not"]}
    per_month_2019 = df.loc[lab & df["year"].eq(2019), "is_fraud"].sum() / pd.Timestamp(ts["label_end"]).month
    logit = {r["feature"]: r for r in t["logit"]}
    ins = [
        {"id": "imbalance", "category": "Risk level", "severity": "high",
         "title": f"Fraud is a needle in a haystack: {pct(base, 3)} of transactions",
         "finding": f"{int(df['is_fraud'].sum()):,} of {len(df):,} labelled transactions are fraudulent (1 in {round(1 / base):,}); "
                    f"they carry {pct(fraud_spend / spend_l.sum(), 2)} of spend (${fraud_spend / 1e6:,.1f}M) because fraud "
                    f"tickets are {o['avg_ticket_fraud'] / o['avg_ticket_legit']:.1f}× larger on average.",
         "why": "Extreme class imbalance means accuracy is a meaningless metric – a model that never flags fraud is 99.88% accurate.",
         "action": "Evaluate detection with precision-recall / PR-AUC and cost-weighted metrics; use stratified sampling or class weights."},
        {"id": "foreign", "category": "Channel", "severity": "high",
         "title": f"In-person foreign transactions are {loc.loc['Foreign', 'mean'] / base:,.0f}× riskier than average",
         "finding": f"Foreign merchants see a {pct(loc.loc['Foreign', 'mean'], 2)} fraud rate vs {pct(loc.loc['Home state', 'mean'], 3)} "
                    f"in the cardholder's home state. Only {pct(loc.loc['Foreign', 'size'] / o['rows'], 2)} of volume is foreign but it "
                    f"accounts for {pct(foreign_fraud_share)} of all fraud.",
         "why": "The synthetic generator (and real-world card-present fraud) concentrates counterfeit use far from the cardholder.",
         "action": "Treat geography relative to the cardholder's home – not merchant geography alone – as a first-class feature; step-up auth abroad."},
        {"id": "online", "category": "Channel", "severity": "high",
         "title": f"Online is {pct(online_fraud_share, 0)} of fraud on {pct(loc.loc['Online', 'size'] / o['rows'], 0)} of volume",
         "finding": f"Card-not-present transactions have a {pct(loc.loc['Online', 'mean'], 2)} fraud rate – "
                    f"{loc.loc['Online', 'mean'] / loc.loc['Home state', 'mean']:,.0f}× the home-state in-person rate. "
                    f"Adjusted for other factors, online carries an odds ratio of {logit['Online']['odds_ratio']:.1f}.",
         "why": "Online is where the absolute fraud count concentrates, so it's where detection effort has the highest payoff.",
         "action": "Prioritise CNP controls (3-D Secure, device fingerprinting, velocity) and monitor online fraud rate as a KPI."},
        {"id": "mcc", "category": "Merchant", "severity": "medium",
         "title": f"{mcc_name(top_mcc.index[0])} is the riskiest merchant category",
         "finding": "Highest fraud rates among categories with ≥ 5,000 transactions: " + "; ".join(
             f"{mcc_name(i)} {pct(r['mean'], 2)} ({r['mean'] / base:,.0f}× avg)" for i, r in top_mcc.iterrows()) + ".",
         "why": "Fraudsters favour goods that are easy to resell or digitally deliverable; MCC-level priors are cheap, strong features.",
         "action": "Add MCC-level risk priors / target encoding; apply tighter thresholds for the top-risk categories."},
        {"id": "amount", "category": "Amount", "severity": "medium",
         "title": f"Fraudulent tickets are larger: median ${a['fraud_median']:,.0f} vs ${a['legit_median']:,.0f}",
         "finding": f"Mann-Whitney U p < 1e-300, rank-biserial r = {a['rank_biserial']:.2f}; KS D = {a['ks']:.2f}. "
                    f"90th percentile fraud ${a['fraud_p90']:,.0f} vs ${a['legit_p90']:,.0f}. "
                    f"Amounts are heavily right-skewed (skew {a['skew_raw']:.1f}) – log scale is essential. But once channel, merchant "
                    f"novelty and card-relative amount are controlled for, raw amount becomes practically flat "
                    f"(OR {logit['log10(amount)']['odds_ratio']:.2f} per 10× larger ticket) while "
                    f"'> 5× the card's median' keeps OR {logit['Amount > 5× card median']['odds_ratio']:.1f}.",
         "why": "Big tickets look risky mostly because risky channels (online, foreign, electronics) have big tickets. "
                "What matters is an amount that is unusual for this card.",
         "action": "Use log-amount and amount relative to the card's own history rather than raw thresholds."},
        {"id": "velocity", "category": "Behaviour", "severity": "high",
         "title": "Bursts give fraud away: rapid repeat use and new merchants",
         "finding": f"Transactions < 10 minutes after the card's previous one are fraud {pct(gap[True], 3)} of the time vs "
                    f"{pct(gap[False], 3)} otherwise ({gap[True] / gap[False]:.1f}×). First visits to a merchant: "
                    f"{pct(nm[True], 3)} vs {pct(nm[False], 4)} for repeat merchants ({nm[True] / nm[False]:,.0f}×). "
                    f"{pct(ep['fraud_new_merchant_share'], 0)} of fraud hits a merchant the card had never used.",
         "why": "Compromised cards are used quickly at unfamiliar merchants – behaviour that deviates from the card's own baseline.",
         "action": "Engineer per-card velocity and novelty features; these are among the strongest independent predictors."},
        {"id": "episodes", "category": "Behaviour", "severity": "medium",
         "title": f"Fraud arrives in {ep['episodes']:,} episodes, not isolated events",
         "finding": f"Grouping a card's fraud with ≤ {EPISODE_GAP_DAYS}-day gaps gives {ep['episodes']:,} episodes on {ep['cards']:,} cards; "
                    f"median {ep['tx_per_episode_median']:.0f} transactions over {ep['duration_days_median']:.1f} days "
                    f"(90th pct: {ep['tx_per_episode_p90']:.0f} tx). In {pct(ep['share_with_legit_during'], 0)} of episodes the genuine "
                    f"cardholder kept transacting during the attack.",
         "why": "Once the first fraud is detected, the rest of the episode is preventable – early detection compounds.",
         "action": "After any confirmed fraud, block/re-issue fast; score subsequent transactions on the card with elevated risk."},
        {"id": "errors", "category": "Errors", "severity": "medium",
         "title": f"Transactions with errors are {err_rate[True] / err_rate[False]:.1f}× more likely to be fraud",
         "finding": f"Error rate overall {pct(o['error_rate'], 2)}; fraud rate when an error occurs {pct(err_rate[True], 3)} vs "
                    f"{pct(err_rate[False], 3)} without. Bad CVV / card-number / expiration errors are signatures of guessed credentials.",
         "why": "Failed authorisation attempts precede or accompany card testing.",
         "action": "Feed recent error counts per card (especially credential errors) into scoring."},
        {"id": "time", "category": "Time", "severity": "low",
         "title": f"Fraud skews to the middle of the day – peak hour {hr.idxmax():02d}:00",
         "finding": f"Fraud rate peaks at {hr.idxmax():02d}:00 ({pct(hr.max(), 3)}) and is lowest at {hr.idxmin():02d}:00 "
                    f"({pct(hr.min(), 3)}). Cramér's V for hour is "
                    f"{next(r['cramers_v'] for r in t['association'] if r['feature'] == 'Hour of day'):.3f} – real but small.",
         "why": "Hour patterns are modest in this data – time-of-day should be a weak supporting feature only.",
         "action": "Prefer card-relative timing (deviation from the cardholder's usual hours) over absolute hour."},
        {"id": "trend", "category": "Time", "severity": "medium",
         "title": f"Fraud is bursty over time – {ts['zero_fraud_months']} of {ts['months_window']} months had none",
         "finding": f"Over {ts['window_label']}, monthly fraud counts are {ts['monthly_fraud_dispersion']:,.0f}× more variable than a "
                    f"Poisson process would predict; peak {ts['peak_fraud_month']} ({ts['peak_fraud_count']:,} frauds). The yearly fraud "
                    f"rate has no monotonic trend (Kendall τ = {ts['fraud_rate_kendall_tau']:.2f}, p = {ts['fraud_rate_kendall_p']:.2f}). "
                    f"Volume grows smoothly (STL trend strength {ts['stl_trend_strength']:.2f}); seasonality is regular but small "
                    f"(±{pct(ts['seasonal_amplitude'], 0)}; February's {pct(ts['feb_effect'], 0)} is just fewer days).",
         "why": "Campaign-driven fraud makes month-level rates unstable – a single month is not evidence of a trend.",
         "action": "Use rolling windows for fraud KPIs and time-based (out-of-time) validation splits for models."},
        {"id": "victims", "category": "Customers", "severity": "low",
         "title": f"{pct(pr['users_victim_share'], 0)} of customers were hit – mostly a matter of exposure",
         "finding": f"Victims are older (median {vv['current_age']['victim_median']:.0f} vs {vv['current_age']['other_median']:.0f}) and hold more "
                    f"cards ({vv['num_credit_cards']['victim_median']:.0f} vs {vv['num_credit_cards']['other_median']:.0f}) – they simply have longer "
                    f"histories (ρ = {pr['exposure_spearman']['rho']:.2f} between yearly transactions and fraud count). Per transaction, the fraud "
                    f"rate still rises from {ab_rate.iloc[0] * 1e4:.1f} bps (18–29) to {ab_rate.max() * 1e4:.1f} bps ({ab_rate.idxmax()}), but "
                    f"18–29s are only observed in 2019–20, near the label cutoff, so period confounds age. Gender: no association "
                    f"(Cramér's V = {pr['gender']['cramers_v']:.2f}, p = {pr['gender']['p']:.2f}).",
         "why": "Lifetime victim counts mostly measure tenure. Demographic rules would be weak and risk proxy discrimination.",
         "action": "Normalise fraud KPIs per transaction and per active month; score behaviour and channel rather than demographics."},
        {"id": "chip", "category": "Channel", "severity": "medium",
         "title": "EMV chip migration did not lower in-person fraud",
         "finding": f"Chip transactions appear in 2015 and reach {pct(chip_share_post, 0)} of in-person volume. In-person fraud rate went from "
                    f"{chip_pre * 1e4:.1f} bps (2010–14) to {chip_post * 1e4:.1f} bps (2015+ labelled period); domestic only: "
                    f"{dom_pre * 1e4:.1f} → {dom_post * 1e4:.1f} bps. Foreign chip transactions are fraudulent {pct(for_post_chip, 1)} of the "
                    f"time. The logistic model's Swipe OR of {logit['Swipe (vs chip)']['odds_ratio']:.2f} reflects this era confound.",
         "why": "In real portfolios EMV cut counterfeit fraud sharply; this synthetic generator does not model that – a "
                "caveat for anyone transferring conclusions to production.",
         "action": "Don't treat entry mode as protective without checking era effects; validate synthetic findings on real data."},
        {"id": "labels", "category": "Data quality", "severity": "high",
         "title": f"Fraud labels stop after {pd.Timestamp(ts['label_end']):%b %Y}",
         "finding": f"The final {ts['unlabelled_months']} months ({ts['unlabelled_tx']:,} transactions) contain zero fraud, against roughly "
                    f"{per_month_2019:,.0f} frauds per month earlier in 2019.",
         "why": "Treating unlabelled recent data as legitimate would bias fraud rates down and teach a model that recent = safe.",
         "action": "Exclude post-cutoff months from rate KPIs (default in this dashboard) and from model training/validation."},
        {"id": "quality", "category": "Data quality", "severity": "low",
         "title": "Data is complete – every null is structural",
         "finding": f"The 2.72M blank merchant states and 2.88M blank zips are exactly the online / foreign transactions; blank "
                    f"Errors? means 'no error'. Effective completeness {pct(q['effective_completeness'], 2)}. "
                    f"{q['duplicates']['rows']:,} identical rows exist but are plausible repeat purchases.",
         "why": "No imputation needed – but naive null handling (e.g. dropping rows without a zip) would delete all online fraud.",
         "action": "Encode missingness as information (online/foreign) rather than imputing it."},
    ]
    return ins


def main():
    needed = ["transactions.parquet", "users.parquet", "cards.parquet", "ingest_report.json"]
    if not all((PROC / f).exists() for f in needed):
        log("processed data not found – running src/ingest.py first (~3 min)")
        subprocess.run([sys.executable, str(SRC / "ingest.py")], check=True)
    df, users, cards = load()
    log(f"loaded {len(df):,} rows")
    ingest = json.loads((PROC / "ingest_report.json").read_text())
    df = engineer(df, users, cards)
    log("engineered")
    S = {}
    S["quality"] = quality(df, users, cards, ingest)
    S["cube_meta"] = cubes(df)
    S["overview"] = overview(df, users, cards)
    ep, S["episodes"] = fraud_episodes(df)
    s = make_sample(df, users)
    S["time_series"] = time_series(df)
    S["profiles"] = profiles(df, users, cards)
    S["sample_meta"] = {"legit_sample": LEGIT_SAMPLE, "fraud_rows": int(df["is_fraud"].sum()),
                        "legit_weight": float((~df["is_fraud"]).sum() / LEGIT_SAMPLE)}
    S["mcc_names"] = {int(m): mcc_name(m) for m in sorted(df["mcc"].unique())}
    S["mcc_groups"] = {int(m): mcc_group(m) for m in sorted(df["mcc"].unique())}
    label_end = df.loc[df["is_fraud"], "timestamp"].max()
    # Tests & insights use the labelled period only: keep just the columns they need, then free the full frame.
    dfl = df.loc[(df["timestamp"] <= label_end).to_numpy(),
                 ["is_fraud", "use_chip", "location", "mcc_group", "mcc", "has_error", "new_merchant", "hour",
                  "dow", "gap_h", "amount", "timestamp", "year"]]
    del df
    gc.collect()
    S["tests"] = tests(dfl, s[s["timestamp"] <= label_end])
    S["insights"] = insights(S, dfl)
    (ART / "stats.json").write_text(json.dumps(S, indent=1, default=py), encoding="utf-8")
    log("done")


if __name__ == "__main__":
    main()
