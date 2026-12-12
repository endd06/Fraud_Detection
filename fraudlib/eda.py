"""EDA helpers (used by 1_eda/ notebooks, and by cleaning, reports and tools).

Importing this module applies the dark chart theme and pandas display options, defines the data paths and loaders,
and provides the check registry used by every EDA notebook. Nothing here modifies source data.
"""
from __future__ import annotations

import re
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import seaborn as sns
from cycler import cycler
from IPython.display import display
from scipy import stats

# ---- paths & options --------------------------------------------------------------------------
T0 = time.time()
pa.set_memory_pool(pa.system_memory_pool())  # returns freed Arrow memory to the OS (lower peak RAM on Windows)
ROOT = Path(__file__).resolve().parents[1]          # project root (folder containing fraudlib/)
DATA = ROOT / "data"
OUTPUTS = ROOT / "1_eda" / "outputs"                # EDA checklists (read by 00_overview and reports/)
if not DATA.is_dir():  # importable without the dataset (tests, CI); notebooks fail on the first missing file
    warnings.warn(f"data/ folder not found at {DATA}: download the dataset (see README) to run the notebooks")
RNG_SEED = 42

TX_FILE = DATA / "credit_card_transactions-ibm_v2.csv"
U0_FILE = DATA / "User0_credit_card_transactions.csv"
USERS_FILE = DATA / "sd254_users.csv"
CARDS_FILE = DATA / "sd254_cards.csv"

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 80)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")

# ---- dark chart theme ------------------------------------------------------------------------
BG, GRID, TEXT, MUTED = "#1a1a19", "#2c2c2a", "#e6e5e0", "#9a9890"
PALETTE = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300", "#9085e9", "#e66767"]
BLUE, ORANGE, GREEN = PALETTE[0], PALETTE[1], PALETTE[2]
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "semibold",
    "axes.titlesize": 11.5, "axes.labelsize": 10, "font.size": 10, "legend.frameon": False,
    "figure.dpi": 110, "figure.figsize": (11, 4), "axes.prop_cycle": cycler(color=PALETTE),
    "axes.titlelocation": "left", "figure.titlesize": 13, "figure.titleweight": "semibold", "axes.axisbelow": True,
})
sns.set_palette(PALETTE)

# ---- loaders ---------------------------------------------------------------------------------
NULLS = [""]  # only empty fields are missing values
TX_STR = ["Time", "Amount", "Use Chip", "Merchant City", "Merchant State", "Errors?", "Is Fraud?"]
TX_TYPES = {"User": pa.int16(), "Card": pa.int8(), "Year": pa.int16(), "Month": pa.int8(), "Day": pa.int8(),
            "Merchant Name": pa.int64(), "Zip": pa.float64(), "MCC": pa.int16(), **{c: pa.string() for c in TX_STR}}


def read_transactions(path=TX_FILE):
    # pyarrow read: integer columns use fixed-width integer types (the read fails on any non-integer value);
    # text columns are dictionary encoded (pandas `category`), values unchanged.
    opts = pacsv.ConvertOptions(column_types=TX_TYPES, null_values=NULLS, strings_can_be_null=True)
    tbl = pacsv.read_csv(path, convert_options=opts)
    for c in TX_STR:
        tbl = tbl.set_column(tbl.schema.get_field_index(c), c, pc.dictionary_encode(tbl.column(c)))
    df = tbl.to_pandas(self_destruct=True)
    pa.default_memory_pool().release_unused()
    return df


def read_users():
    return pd.read_csv(USERS_FILE, keep_default_na=False, na_values=NULLS)


def read_cards():
    return pd.read_csv(CARDS_FILE, keep_default_na=False, na_values=NULLS)


# ---- check registry --------------------------------------------------------------------------
CHECKS: list[dict] = []


def pct(n, d):
    return 100.0 * n / d if d else np.nan


def record(table, check, criterion, count, base):
    # Register one check result (count of rows matching `criterion` out of `base` rows).
    CHECKS.append({"Table": table, "Check": check, "Criterion": criterion,
                   "Count": int(count), "Base": int(base), "Percent": pct(count, base)})
    return int(count)


def show_checks(*tables, since=0):
    # Display the checks registered since index `since` (optionally only for some tables).
    df = pd.DataFrame(CHECKS[since:])
    if tables and not df.empty:
        df = df[df["Table"].isin(tables)]
    display(df.reset_index(drop=True))


def save_checks(notebook):
    # Write this notebook's checklist to 1_eda/outputs/checks_<notebook>.csv (read by 00_overview and reports/).
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(CHECKS)
    df.insert(0, "Notebook", notebook)
    path = OUTPUTS / f"checks_{notebook}.csv"
    df.to_csv(path, index=False)
    return path


# ---- categorical helpers ----------------------------------------------------------------------
def cat_mask(s, per_category_bool):
    # Row-level boolean from a boolean computed per category (nulls -> False). Avoids 24M string ops.
    lut = np.append(np.asarray(per_category_bool, dtype=bool), False)
    return lut[s.cat.codes.to_numpy()]


def cat_values(s, per_category_values, dtype="float64"):
    # Row-level float array from a value computed per category (nulls -> NaN).
    lut = np.append(np.asarray(per_category_values, dtype=dtype), np.nan).astype(dtype)
    return lut[s.cat.codes.to_numpy()]


def value_table(s, top=None, name=None):
    # Frequency table with counts and percentages (nulls shown as <null>).
    vc = s.value_counts(dropna=False)
    vc = vc[vc > 0]
    out = pd.DataFrame({"Count": vc, "Percent": 100 * vc / len(s)})
    out.index = ["<null>" if pd.isna(i) else i for i in out.index]
    out.index.name = name or s.name
    return out.head(top) if top else out


# ---- structure helpers -----------------------------------------------------------------------
def inventory(df):
    rows = []
    for c in df.columns:
        s = df[c]
        nn = int(s.notna().sum())
        uniq = s.dropna().unique()
        rows.append({"Column": c, "Dtype": str(s.dtype), "Non-null": nn, "Null": len(s) - nn,
                     "Distinct": int(s.nunique(dropna=True)),
                     "Examples": ", ".join(str(v) for v in uniq[:3])})
    return pd.DataFrame(rows).set_index("Column")


PATTERNS = [("integer", r"^-?\d+$"), ("decimal", r"^-?\d+\.\d+$"), ("currency", r"^-?\$\d+(\.\d+)?$"),
            ("month/year", r"^\d{2}/\d{4}$"), ("time HH:MM", r"^\d{2}:\d{2}$"), ("yes/no flag", r"(?i)^(yes|no)$")]


def classify(v):
    for name, rx in PATTERNS:
        if re.match(rx, v):
            return name
    return "other"


def pattern_profile(df, table):
    # Rows per content pattern for every text column (each distinct value classified once).
    rows = []
    for c in df.columns:
        s = df[c]
        if not (isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object):
            continue
        vc = s.value_counts(dropna=True)
        vc = vc[vc > 0]
        kinds = pd.Series([classify(str(v)) for v in vc.index], index=vc.index)
        counts = vc.groupby(kinds.to_numpy()).sum()
        rows.append({"Table": table, "Column": c, "Dtype": str(s.dtype),
                     **{k: int(counts.get(k, 0)) for k, _ in PATTERNS}, "other": int(counts.get("other", 0))})
    return pd.DataFrame(rows)


def null_table(df, table):
    n = df.isna().sum()
    return pd.DataFrame({"Table": table, "Column": n.index, "Null": n.to_numpy(), "Percent": 100 * n.to_numpy() / len(df)})


def record_nulls(df, table):
    nt = null_table(df, table)
    for r in nt[nt["Null"] > 0].itertuples():
        record(table, f"Null {r.Column}", f"'{r.Column}' is empty", r.Null, len(df))
    return nt


def record_whitespace(df, table):
    # Criterion: leading or trailing whitespace, or whitespace only.
    for c in df.columns:
        s = df[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            cats = s.cat.categories.astype(str)
            n = int(cat_mask(s, cats != cats.str.strip()).sum())
        elif s.dtype == object:
            v = s.dropna().astype(str)
            n = int((v != v.str.strip()).sum())
        else:
            continue
        record(table, f"Whitespace {c}", "leading/trailing/only whitespace", n, len(df))


def null_bar(nt, title="Columns containing null values"):
    nz = nt[nt["Null"] > 0].sort_values("Percent")
    if nz.empty:
        print("No column contains null values.")
        return
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(nz) + 1.2))
    ax.barh(nz["Column"], nz["Percent"], color=BLUE, height=0.6)
    for y, (p, n) in enumerate(zip(nz["Percent"], nz["Null"])):
        ax.text(p + 0.8, y, f"{p:.2f}%  ({n:,})", va="center", color=TEXT, fontsize=9)
    ax.set_xlim(0, 115)
    ax.set_xlabel("Null values (% of rows)")
    ax.set_title(title)
    ax.grid(axis="y", visible=False)
    plt.tight_layout()
    plt.show()


# ---- hashing / keys --------------------------------------------------------------------------
def row_hash(df, cols=None):
    # 64-bit hash per row, computed column by column (no full copy of the frame).
    h = np.zeros(len(df), dtype="uint64")
    for c in cols or df.columns:
        s = df[c]
        v = s.cat.codes.to_numpy() if isinstance(s.dtype, pd.CategoricalDtype) else s.to_numpy()
        if v.dtype == object:
            v = v.astype(str)
        np.multiply(h, np.uint64(1_000_003), out=h)
        np.bitwise_xor(h, pd.util.hash_array(v), out=h)
    return pd.Series(h)


def key_duplicates(df, cols):
    # Rows whose values in `cols` repeat an earlier row.
    return int(row_hash(df, cols).duplicated().sum())


def luhn_ok(number):
    digits = [int(d) for d in str(number)][::-1]
    total = sum(d if i % 2 == 0 else (d * 2 - 9 if d * 2 > 9 else d * 2) for i, d in enumerate(digits))
    return total % 10 == 0


US_CODES = set("AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND "
               "OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC".split())


# ---- statistics ------------------------------------------------------------------------------
def describe_plus(columns):
    # describe() + skewness + excess kurtosis, one column at a time (keeps memory flat on 24M rows).
    out = {}
    for name, v in columns.items():
        x = pd.Series(np.asarray(v, dtype="float64")).dropna()
        d = x.describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
        d["skewness"], d["excess kurtosis"] = stats.skew(x.to_numpy()), stats.kurtosis(x.to_numpy())
        out[name] = d
        del x
    return pd.DataFrame(out).T


def tukey(x, k):
    q1, q3 = np.nanpercentile(x, [25, 75])
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    return lo, hi, int((x < lo).sum()), int((x > hi).sum())


def tukey_table(table, targets):
    # Tukey fences (k = 1.5 and 3) for each (column, values) in `targets`; registers one check per fence.
    rows = []
    for col, x in targets:
        for k in (1.5, 3.0):
            lo, hi, nlo, nhi = tukey(x, k)
            rows.append({"Table": table, "Column": col, "k": k, "Lower fence": lo, "Upper fence": hi,
                         "Below": nlo, "Above": nhi, "Percent outside": pct(nlo + nhi, np.isfinite(x).sum())})
            record(table, f"{col} outside Tukey fences k={k}", f"< {lo:,.2f} or > {hi:,.2f}", nlo + nhi, len(x))
    return pd.DataFrame(rows)


def crosstab_codes(key, flag):
    # Contingency table of a key vs a boolean flag, via groupby (memory-light).
    t = pd.DataFrame({"k": key, "f": flag}).groupby(["k", "f"], observed=True).size().unstack(fill_value=0)
    return t.reindex(columns=[False, True], fill_value=0)


def cramers_v(ct):
    chi2, p, dof, _ = stats.chi2_contingency(ct.to_numpy())
    return chi2, p, dof, np.sqrt(chi2 / (ct.to_numpy().sum() * (min(ct.shape) - 1)))


# ---- chart helpers ---------------------------------------------------------------------------
def _compact(v, _=None):
    for div, suf in ((1e9, "B"), (1e6, "M"), (1e3, "k")):
        if abs(v) >= div:
            return f"{v / div:.4g}{suf}"
    return f"{v:g}"


def thousands(ax, axis="y"):
    # Compact tick labels for counts (e.g. 250k, 1.5M) with at most 6 ticks.
    a = ax.yaxis if axis == "y" else ax.xaxis
    a.set_major_locator(mtick.MaxNLocator(6))
    a.set_major_formatter(mtick.FuncFormatter(_compact))


def hbar(ax, s, title, top=None):
    vc = s.value_counts(dropna=False)
    vc = vc[vc > 0]
    vc.index = vc.index.astype(object)
    if top:
        vc = vc.head(top)
    labels = ["<null>" if pd.isna(i) else str(i) for i in vc.index]
    ax.barh(labels[::-1], vc.to_numpy()[::-1], color=BLUE, height=0.65)
    ax.set_title(title)
    thousands(ax, "x")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", labelsize=8.5)


BOX = dict(patch_artist=True, boxprops=dict(facecolor=BLUE, alpha=0.6, edgecolor=TEXT), medianprops=dict(color=TEXT),
           whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED),
           flierprops=dict(marker=".", markersize=2, markerfacecolor=ORANGE, markeredgecolor="none", alpha=0.4),
           vert=False, widths=0.5)
