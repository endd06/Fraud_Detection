"""Behaviour features (3_features/20_card_behaviour, F2–F10), built only from each card's earlier transactions.

All functions take arrays that are already in **card timeline order**: sorted by card, then minute, then tx_id
(see `timeline_order`). Each value describes a transaction using only rows that come *before* it on the same card,
so a feature never sees the transaction itself or anything later. tests/test_features.py checks every function
against a slow, literal re-implementation and checks that adding later transactions never changes earlier values.
"""
import numpy as np
import pandas as pd


def timeline_order(card, minute, tx_id):
    """Row order that sorts by card, then minute, then tx_id (ties at the same minute keep the original order)."""
    return np.lexsort((tx_id, minute, card))


def first_rows(card):
    """True on the first row of each card."""
    card = np.asarray(card)
    return np.r_[True, card[1:] != card[:-1]]


def window_key(card, minute):
    """Sortable key: card-major, then minute. Rows of one card are within 10**8 minutes (190 years) of each other."""
    minute = np.asarray(minute, dtype=np.int64)
    return pd.factorize(np.asarray(card))[0].astype(np.int64) * 10**8 + (minute - minute.min())


def window_start(key, minutes):
    """For each row, the first earlier row of the same card less than `minutes` minutes before it."""
    return np.searchsorted(key, key - minutes, side="right")


def count_in_window(key, minutes):
    """Number of earlier transactions on the card in the last `minutes` minutes (F2: tx_count_24h)."""
    return np.arange(len(key)) - window_start(key, minutes)


def sum_in_window(key, values, minutes):
    """Sum of `values` over the card's earlier transactions in the last `minutes` minutes (F7, F8)."""
    running = np.r_[0, np.cumsum(values)]
    return running[np.arange(len(key))] - running[window_start(key, minutes)]


def seconds_since_previous(card, minute):
    """Seconds since the card's previous transaction (minute resolution); empty for the card's first (F2)."""
    secs = np.r_[0, np.diff(np.asarray(minute, dtype=np.int64))].astype("float64") * 60
    secs[first_rows(card)] = np.nan
    return secs


def first_time(card, values):
    """1 if the card has not had this value before (merchant: F3, shop type: F5), else 0."""
    return (~pd.DataFrame({"card": np.asarray(card), "v": np.asarray(values)}).duplicated()).to_numpy().astype("int8")


def n_previous(card):
    """Number of earlier transactions on the card."""
    idx = np.arange(len(card))
    return idx - np.maximum.accumulate(np.where(first_rows(card), idx, 0))


def amount_vs_usual(card, amount, window=100, min_periods=10):
    """Purchase amount ÷ median of the card's previous `window` purchases (at least `min_periods`); empty for
    refunds, zero amounts and cards with too little history (F4)."""
    amount = np.asarray(amount, dtype="float64")
    card = np.asarray(card)
    purchase = amount > 0
    usual = (pd.Series(amount[purchase]).groupby(card[purchase], sort=False)
             .transform(lambda s: s.rolling(window, min_periods=min_periods).median().shift(1))).to_numpy()
    ratio = np.full(len(amount), np.nan)
    ratio[purchase] = amount[purchase] / usual
    return ratio


def hour_share(card, hour, min_history=10):
    """Share of the card's earlier transactions made in the same hour of the day; empty with fewer than
    `min_history` earlier transactions (F9)."""
    n_prev = n_previous(card)
    same = pd.DataFrame({"card": np.asarray(card), "hour": np.asarray(hour)}).groupby(["card", "hour"], sort=False).cumcount().to_numpy()
    return np.where(n_prev >= min_history, same / np.maximum(n_prev, 1), np.nan)


def spend_vs_usual(card, minute, key, purchase_amount, spend_24h, days=30):
    """(spend in the last 24 h + this purchase) ÷ average daily spend over the previous `days` days; empty until
    the card has `days` days of history or when it spent nothing in them (F10)."""
    minute = np.asarray(minute, dtype=np.int64)
    rows = np.arange(len(key))
    spend_window = sum_in_window(key, purchase_amount, days * 24 * 60)
    first_minute = minute[np.maximum.accumulate(np.where(first_rows(card), rows, 0))]
    usual_daily = np.where((minute - first_minute >= days * 24 * 60) & (spend_window > 0), spend_window / days, np.nan)
    return (spend_24h + purchase_amount) / usual_daily


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km (F6: distance from the customer's home to the merchant's ZIP)."""
    lat1, lat2, dlon = np.radians(lat1), np.radians(lat2), np.radians(np.asarray(lon2) - np.asarray(lon1))
    hav = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(hav, 0, 1)))
