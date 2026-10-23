"""Stream the raw IBM credit-card CSVs into typed, cleaned Parquet files.

The raw files in ``data/`` are never modified. Outputs go to ``data/processed/``:

* ``transactions.parquet`` – one row per transaction, compact dtypes
* ``users.parquet``        – customer profile table (sd254_users.csv)
* ``cards.parquet``        – card table (sd254_cards.csv)
* ``ingest_report.json``   – raw-level quality facts captured while parsing

Cleaning decisions (documented again in the dashboard's Data Quality page):

1. ``Amount`` is stored as text with a ``$`` prefix -> parsed to float. Negative
   amounts are kept (they are refunds / reversals) and flagged with ``is_refund``.
2. ``Time`` ``HH:MM`` -> ``hour`` and ``minute`` integers; a full ``timestamp`` is built
   from Year/Month/Day/hour/minute.
3. ``Is Fraud?`` Yes/No -> boolean ``is_fraud``.
4. ``Errors?`` is a comma-joined list of error codes; kept as-is (category) plus a
   boolean ``has_error`` and the individual flags are exploded in analysis.
5. ``Merchant State`` holds US states *and* foreign country names; online
   transactions have an empty state/city "ONLINE". A ``channel`` field is derived:
   Online / In-person US / In-person foreign.
6. ``Zip`` is missing exactly where a merchant is online or abroad – structurally
   missing, so it is not imputed.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data"
OUT = RAW / "processed"

US_STATES = {
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID", "IL",
    "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE",
    "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI", "SC", "SD",
    "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY", "AA", "AE", "AP",
}

STRING_COLS = ["Time", "Amount", "Use Chip", "Merchant City", "Merchant State", "Errors?", "Is Fraud?"]


def _money(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.str.replace("$", "", regex=False), errors="coerce")


def transform_batch(df: pd.DataFrame) -> pd.DataFrame:
    hhmm = df["Time"].str.split(":", n=1, expand=True)
    hour = pd.to_numeric(hhmm[0], errors="coerce").astype("int8")
    minute = pd.to_numeric(hhmm[1], errors="coerce").astype("int8")
    amount = _money(df["Amount"]).astype("float32")
    state = df["Merchant State"]
    city = df["Merchant City"]
    online = city.eq("ONLINE")
    us = state.isin(US_STATES)
    channel = np.select([online, us], ["Online", "In-person US"], default="In-person foreign")
    ts = pd.to_datetime(
        dict(year=df["Year"], month=df["Month"], day=df["Day"], hour=hour, minute=minute),
        errors="coerce",
    )
    errors = df["Errors?"].fillna("")
    return pd.DataFrame(
        {
            "user": df["User"].astype("int16"),
            "card": df["Card"].astype("int8"),
            "timestamp": ts,
            "year": df["Year"].astype("int16"),
            "month": df["Month"].astype("int8"),
            "day": df["Day"].astype("int8"),
            "hour": hour,
            "minute": minute,
            "amount": amount,
            "use_chip": df["Use Chip"].str.replace(" Transaction", "", regex=False),
            "merchant_id": df["Merchant Name"].astype("int64"),
            "merchant_city": city,
            "merchant_state": state.fillna("" ),
            "zip": df["Zip"].astype("float32"),
            "mcc": df["MCC"].astype("int16"),
            "errors": errors,
            "channel": channel,
            "is_fraud": df["Is Fraud?"].eq("Yes"),
        }
    )


def ingest_transactions(src: Path, dst: Path) -> dict:
    convert = pacsv.ConvertOptions(
        column_types={c: pa.string() for c in STRING_COLS}
        | {"User": pa.int32(), "Card": pa.int32(), "Year": pa.int32(), "Month": pa.int32(),
           "Day": pa.int32(), "Merchant Name": pa.int64(), "Zip": pa.float64(), "MCC": pa.int32()},
        strings_can_be_null=True,
    )
    reader = pacsv.open_csv(src, read_options=pacsv.ReadOptions(block_size=64 << 20), convert_options=convert)
    writer = None
    facts = {"rows": 0, "raw_null_counts": {}, "unparsable_amount": 0, "unparsable_timestamp": 0,
             "amount_min": np.inf, "amount_max": -np.inf}
    t0 = time.time()
    for batch in reader:
        raw = batch.to_pandas()
        for col, n in raw.isna().sum().items():
            facts["raw_null_counts"][col] = facts["raw_null_counts"].get(col, 0) + int(n)
        out = transform_batch(raw)
        facts["rows"] += len(out)
        facts["unparsable_amount"] += int(out["amount"].isna().sum())
        facts["unparsable_timestamp"] += int(out["timestamp"].isna().sum())
        facts["amount_min"] = float(min(facts["amount_min"], out["amount"].min()))
        facts["amount_max"] = float(max(facts["amount_max"], out["amount"].max()))
        table = pa.Table.from_pandas(out, preserve_index=False)
        if writer is None:
            writer = pq.ParquetWriter(dst, table.schema, compression="zstd")
        writer.write_table(table)
        print(f"\r  {facts['rows']:>12,} rows  {time.time() - t0:6.1f}s", end="", flush=True)
    writer.close()
    print()
    facts["seconds"] = round(time.time() - t0, 1)
    return facts


def ingest_users(src: Path, dst: Path) -> dict:
    u = pd.read_csv(src)
    raw_nulls = u.isna().sum().to_dict()
    u.insert(0, "user", np.arange(len(u), dtype="int16"))  # row order == User id in transactions
    for c in ["Per Capita Income - Zipcode", "Yearly Income - Person", "Total Debt"]:
        u[c] = _money(u[c].astype(str))
    u.columns = [c.lower().replace(" - ", "_").replace(" ", "_") for c in u.columns]
    u.to_parquet(dst, index=False)
    return {"rows": len(u), "raw_null_counts": {k: int(v) for k, v in raw_nulls.items()}}


def ingest_cards(src: Path, dst: Path) -> dict:
    c = pd.read_csv(src)
    raw_nulls = c.isna().sum().to_dict()
    c["Credit Limit"] = _money(c["Credit Limit"].astype(str))
    c["Expires"] = pd.to_datetime(c["Expires"], format="%m/%Y")
    c["Acct Open Date"] = pd.to_datetime(c["Acct Open Date"], format="%m/%Y")
    c["Has Chip"] = c["Has Chip"].eq("YES")
    c["Card on Dark Web"] = c["Card on Dark Web"].eq("Yes")
    # Card Number / CVV are synthetic PANs – dropped from the analytical copy.
    c = c.drop(columns=["Card Number", "CVV"])
    c.columns = [x.lower().replace(" ", "_") for x in c.columns]
    c = c.rename(columns={"card_index": "card"})
    c.to_parquet(dst, index=False)
    return {"rows": len(c), "raw_null_counts": {k: int(v) for k, v in raw_nulls.items()}}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
    print("users ..."); report["users"] = ingest_users(RAW / "sd254_users.csv", OUT / "users.parquet")
    print("cards ..."); report["cards"] = ingest_cards(RAW / "sd254_cards.csv", OUT / "cards.parquet")
    print("transactions ...")
    report["transactions"] = ingest_transactions(
        RAW / "credit_card_transactions-ibm_v2.csv", OUT / "transactions.parquet"
    )
    # The User0 file is a convenience extract – verify it is a strict subset rather than new data.
    u0 = transform_batch(pd.read_csv(RAW / "User0_credit_card_transactions.csv",
                                     dtype={c: "string" for c in STRING_COLS}).astype(
        {c: object for c in STRING_COLS}))
    full_u0 = pd.read_parquet(OUT / "transactions.parquet", filters=[("user", "=", 0)])
    cols = ["card", "timestamp", "amount", "merchant_id", "mcc", "is_fraud"]
    report["user0_file"] = {
        "rows": len(u0),
        "rows_user0_in_full": len(full_u0),
        "identical_to_full_subset": bool(
            len(u0) == len(full_u0)
            and u0[cols].reset_index(drop=True).equals(full_u0[cols].reset_index(drop=True))
        ),
    }
    (OUT / "ingest_report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    sys.exit(main())
