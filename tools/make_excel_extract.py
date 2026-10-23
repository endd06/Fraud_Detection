"""Write an Excel-friendly extract of the transactions file (which is too large for Excel: 24.4M rows, limit ~1.05M).

    python tools/make_excel_extract.py            -> data/samples/transactions_explore.xlsx

Sheets: About (column guide), Random sample, All fraud, Card histories (full history of a few cards with fraud).
The raw file is not modified. Values are shown as in the file; two helper columns are added for readability:
`Date & time` (from Year/Month/Day/Time) and `Amount ($)` (numeric value of the Amount text).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fraudlib.eda import TX_FILE, read_transactions  # noqa: E402

SAMPLE_ROWS = 100_000
N_CARDS = 4
SEED = 42
OUT = ROOT / "data" / "samples" / "transactions_explore.xlsx"

COLUMN_GUIDE = [
    ("tx_id", "Row number in the original CSV (0-based); added for reference."),
    ("Date & time", "Added: Year, Month, Day and Time combined."),
    ("User", "Customer number (0–1,999). Matches the row position in sd254_users.csv."),
    ("Card", "The customer's card number, 0-based (0 = the customer's first card in the cards file). Not a card type."),
    ("Year / Month / Day / Time", "When the transaction happened (minute precision; no seconds)."),
    ("Amount", "As in the file: text with a '$' (e.g. $134.09; refunds look like $-96.00)."),
    ("Amount ($)", "Added: the Amount as a number, so you can sort and filter it."),
    ("Use Chip", "Entry mode: Swipe, Chip or Online Transaction."),
    ("Merchant Name", "Merchant identifier (a 19-digit number, kept as text so Excel does not round it). Not a name."),
    ("Merchant City", "City of the merchant, or ONLINE for online merchants."),
    ("Merchant State", "US state code, a country name for foreign merchants, or empty for online merchants."),
    ("Zip", "Merchant ZIP code; empty for online and foreign merchants."),
    ("MCC", "Merchant category code (4 digits, e.g. 5411 = grocery stores)."),
    ("Errors?", "Error codes on the transaction (comma-separated), empty if none."),
    ("Is Fraud?", "Yes / No. Note: no transaction after 27 Oct 2019 is labelled Yes (labels stop there). "
                  "Fraud rows are highlighted in red in the data sheets."),
]


def readable(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    when = pd.to_datetime(dict(year=out["Year"], month=out["Month"], day=out["Day"])) + \
        pd.to_timedelta(out["Time"].astype(str) + ":00")
    out.insert(1, "Date & time", when)
    amt = pd.to_numeric(out["Amount"].astype(str).str.replace("$", "", regex=False), errors="coerce")
    out.insert(out.columns.get_loc("Amount") + 1, "Amount ($)", amt)
    out["Merchant Name"] = out["Merchant Name"].astype(str)
    out["Zip"] = out["Zip"].astype("Int64")
    for c in out.columns:
        if isinstance(out[c].dtype, pd.CategoricalDtype):
            out[c] = out[c].astype(object)
    return out


def main() -> None:
    print("reading", TX_FILE.name, "…")
    tx = read_transactions(TX_FILE)
    tx.insert(0, "tx_id", np.arange(len(tx), dtype=np.int64))
    rng = np.random.default_rng(SEED)
    fraud = (tx["Is Fraud?"] == "Yes").to_numpy()

    sample = tx.iloc[np.sort(rng.choice(len(tx), SAMPLE_ROWS, replace=False))]
    all_fraud = tx[fraud]
    # A few cards that had fraud, with a manageable history length (2,000–6,000 transactions)
    per_card = tx.groupby(["User", "Card"], observed=True).agg(rows=("tx_id", "size"),
                                                                frauds=("Is Fraud?", lambda s: (s == "Yes").sum()))
    candidates = per_card[(per_card["frauds"] >= 5) & per_card["rows"].between(2_000, 6_000)].sort_index()
    pick = candidates.iloc[rng.choice(len(candidates), N_CARDS, replace=False)].index
    key = pd.MultiIndex.from_arrays([tx["User"], tx["Card"]])
    histories = tx[key.isin(pick)]
    del tx

    sheets = {"Random sample": readable(sample), "All fraud": readable(all_fraud), "Card histories": readable(histories)}
    about_rows = [
        ("Random sample", f"{len(sample):,} transactions drawn at random (seed {SEED}) from all 24,386,900. "
                          f"Representative of the whole file; about 0.1% are fraud."),
        ("All fraud", f"All {len(all_fraud):,} transactions labelled Is Fraud? = Yes, in file order (by customer, card, time)."),
        ("Card histories", f"Complete history of {N_CARDS} cards that had fraud ({len(histories):,} rows): "
                           + ", ".join(f"User {u} / Card {c}" for u, c in pick)
                           + ". Shows normal activity before, during and after fraud."),
    ]

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(OUT, engine="xlsxwriter", datetime_format="yyyy-mm-dd hh:mm") as xw:
        wb = xw.book
        h1 = wb.add_format({"bold": True, "font_size": 14})
        bold = wb.add_format({"bold": True})
        wrap = wb.add_format({"text_wrap": True, "valign": "top"})
        head = wb.add_format({"bold": True, "bg_color": "#2a78d6", "font_color": "#ffffff", "border": 0})
        red = wb.add_format({"bg_color": "#fbe1e1"})
        money = wb.add_format({"num_format": "#,##0.00"})

        about = wb.add_worksheet("About")
        about.set_column(0, 0, 26)
        about.set_column(1, 1, 110)
        about.write(0, 0, "Transactions — Excel extract", h1)
        about.write(1, 0, f"The full file ({TX_FILE.name}, 24,386,900 rows) exceeds Excel's 1,048,576-row limit, "
                          "so this workbook holds smaller slices of it. Values are as in the file, except the two "
                          "'Added' columns.", wrap)
        r = 3
        about.write(r, 0, "Sheet", bold); about.write(r, 1, "What it contains", bold)
        for name, text in about_rows:
            r += 1
            about.write(r, 0, name); about.write(r, 1, text, wrap)
        r += 2
        about.write(r, 0, "Column", bold); about.write(r, 1, "Meaning", bold)
        for col, text in COLUMN_GUIDE:
            r += 1
            about.write(r, 0, col); about.write(r, 1, text, wrap)

        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            for j, col in enumerate(df.columns):
                ws.write(0, j, col, head)
                width = {"Date & time": 17, "Merchant Name": 22, "Use Chip": 18, "Merchant City": 16,
                         "Errors?": 22, "Merchant State": 14}.get(col, max(8, len(col) + 2))
                ws.set_column(j, j, width, money if col == "Amount ($)" else None)
            ws.freeze_panes(1, 0)
            ws.autofilter(0, 0, len(df), len(df.columns) - 1)
            fcol = chr(ord("A") + df.columns.get_loc("Is Fraud?"))
            ws.conditional_format(1, 0, len(df), len(df.columns) - 1,
                                  {"type": "formula", "criteria": f'=${fcol}2="Yes"', "format": red})
    print(f"wrote {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 2**20:.1f} MB)")
    for name, df in sheets.items():
        print(f"  {name:<15} {len(df):>8,} rows")


if __name__ == "__main__":
    main()
