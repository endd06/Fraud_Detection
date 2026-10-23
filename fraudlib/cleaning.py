"""Cleaning helpers (used by 2_cleaning/ notebooks 10–14).

* Raw files in data/ are never modified. Each dataset notebook writes a *stage* file to data/cleaned/stage/;
  14_link_and_finalise.ipynb enforces consistency between datasets and writes the final files to data/cleaned/.
* Every cleaning step is logged with the rule applied and the row counts before/after (see log_step).
* Linking keys: users.user_id (= original row position in sd254_users.csv), cards (User, CARD INDEX),
  transactions (User, Card) and tx_id (= original row number in the transactions CSV).
"""
from __future__ import annotations

import pandas as pd
from IPython.display import display

from fraudlib.eda import (ROOT, TX_FILE, U0_FILE, US_CODES, cat_mask, read_cards,  # raw loaders + shared helpers
                          read_transactions, read_users)

CLEANED = ROOT / "data" / "cleaned"
STAGE = CLEANED / "stage"
STAGE.mkdir(parents=True, exist_ok=True)

LOG: list[dict] = []


def log_step(dataset, step, rule, rows_before, rows_after, note=""):
    # Record one cleaning step: what rule was applied and how many rows it removed / moved.
    LOG.append({"Dataset": dataset, "Step": step, "Rule": rule, "Rows before": int(rows_before),
                "Rows after": int(rows_after), "Rows removed / moved": int(rows_before) - int(rows_after),
                "Note": note})


def show_log(dataset=None):
    df = pd.DataFrame(LOG)
    if dataset is not None and not df.empty:
        df = df[df["Dataset"] == dataset]
    display(df.reset_index(drop=True) if not df.empty else pd.DataFrame(columns=["Dataset", "Step", "Rule"]))


def save_log(name):
    path = STAGE / f"log_{name}.csv"
    pd.DataFrame(LOG, columns=["Dataset", "Step", "Rule", "Rows before", "Rows after", "Rows removed / moved",
                               "Note"]).to_csv(path, index=False)
    return path


def save_table(df, name, final=False):
    path = (CLEANED if final else STAGE) / f"{name}.parquet"
    df.to_parquet(path, index=False, compression="zstd")
    return path


def load_table(name, final=False):
    return pd.read_parquet((CLEANED if final else STAGE) / f"{name}.parquet")


def card_key(user, card):
    # Integer key for (User, card index); card indexes are < 100.
    return user.astype("int64") * 100 + card.astype("int64")
