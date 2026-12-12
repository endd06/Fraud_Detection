"""Behaviour features (fraudlib/features.py): each function against a slow, literal version of its definition, and
the no-leakage property: a transaction's features never change when later transactions are added or edited."""
import numpy as np
import pandas as pd
import pytest

from fraudlib import features as F

DAY = 24 * 60


def make_timeline(seed=0, cards=4, per_card=120):
    """Synthetic transactions in card timeline order: several per minute at times, refunds, repeat merchants."""
    rng = np.random.default_rng(seed)
    rows = []
    tx_id = 0
    for c in rng.permutation(np.arange(cards)) * 100 + 7:                       # card keys out of order
        minute = 5_000_000 + int(rng.integers(0, 3 * DAY))
        for _ in range(per_card):
            minute += int(rng.choice([0, 0, 1, 30, 200, 900, 2000, 5000]))     # ties and gaps from 0 to 3.5 days
            amount = float(rng.choice([-25.0, 0.0, 5.0, 12.5, 40.0, 80.0, 300.0, 1200.0]))
            rows.append((c, minute, tx_id, amount, int(rng.integers(0, 15)), int(rng.integers(0, 4)), bool(rng.random() < 0.1)))
            tx_id += 1
    df = pd.DataFrame(rows, columns=["card", "minute", "tx_id", "amount", "merchant", "mcc", "error"])
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)            # shuffle, then sort as in the notebook
    order = F.timeline_order(df["card"].to_numpy(), df["minute"].to_numpy(), df["tx_id"].to_numpy())
    return df.iloc[order].reset_index(drop=True)


def all_features(df):
    card, minute, amount = df["card"].to_numpy(), df["minute"].to_numpy(), df["amount"].to_numpy()
    key = F.window_key(card, minute)
    purchases = np.where(amount > 0, amount, 0.0)
    spend_24h = F.sum_in_window(key, purchases, DAY)
    return pd.DataFrame({
        "secs": F.seconds_since_previous(card, minute),
        "count_24h": F.count_in_window(key, DAY),
        "spend_1h": F.sum_in_window(key, purchases, 60),
        "spend_24h": spend_24h,
        "errors_24h": F.sum_in_window(key, df["error"].to_numpy().astype(np.int64), DAY),
        "first_merchant": F.first_time(card, df["merchant"].to_numpy()),
        "first_mcc": F.first_time(card, df["mcc"].to_numpy()),
        "n_prev": F.n_previous(card),
        "amount_vs_usual": F.amount_vs_usual(card, amount, window=5, min_periods=3),
        "hour_share": F.hour_share(card, (minute // 60) % 24, min_history=10),
        "spend_vs_usual": F.spend_vs_usual(card, minute, key, purchases, spend_24h, days=2),
    })


def earlier(df, i):
    """The rows before row i on the same card (the only rows a feature may use)."""
    same = df["card"].to_numpy() == df["card"].iat[i]
    return df[same & (np.arange(len(df)) < i)]


@pytest.fixture(scope="module")
def tl():
    df = make_timeline()
    return df, all_features(df)


def test_timeline_is_sorted_by_card_minute_tx(tl):
    df, _ = tl
    assert df.equals(df.sort_values(["card", "minute", "tx_id"]).reset_index(drop=True))


def test_against_literal_definitions(tl):
    df, f = tl
    for i in range(len(df)):
        prev = earlier(df, i)
        m, amt = df["minute"].iat[i], df["amount"].iat[i]
        recent = prev[m - prev["minute"] < DAY]
        assert f["n_prev"].iat[i] == len(prev)
        assert f["count_24h"].iat[i] == len(recent)
        assert f["spend_24h"].iat[i] == pytest.approx(recent["amount"].clip(lower=0).sum())
        assert f["spend_1h"].iat[i] == pytest.approx(prev[m - prev["minute"] < 60]["amount"].clip(lower=0).sum())
        assert f["errors_24h"].iat[i] == recent["error"].sum()
        assert f["first_merchant"].iat[i] == int(df["merchant"].iat[i] not in set(prev["merchant"]))
        assert f["first_mcc"].iat[i] == int(df["mcc"].iat[i] not in set(prev["mcc"]))
        if len(prev):
            assert f["secs"].iat[i] == (m - prev["minute"].iat[-1]) * 60
        else:
            assert np.isnan(f["secs"].iat[i])
        bought = prev.loc[prev["amount"] > 0, "amount"].to_numpy()[-5:]
        if amt > 0 and len(bought) >= 3:
            assert f["amount_vs_usual"].iat[i] == pytest.approx(amt / np.median(bought))
        else:
            assert np.isnan(f["amount_vs_usual"].iat[i])
        if len(prev) >= 10:
            same_hour = ((prev["minute"] // 60) % 24 == (m // 60) % 24).sum()
            assert f["hour_share"].iat[i] == pytest.approx(same_hour / len(prev))
        else:
            assert np.isnan(f["hour_share"].iat[i])
        first_minute = prev["minute"].iat[0] if len(prev) else m
        window = prev[m - prev["minute"] < 2 * DAY]["amount"].clip(lower=0).sum()
        if m - first_minute >= 2 * DAY and window > 0:
            expected = (recent["amount"].clip(lower=0).sum() + max(amt, 0)) / (window / 2)
            assert f["spend_vs_usual"].iat[i] == pytest.approx(expected)
        else:
            assert np.isnan(f["spend_vs_usual"].iat[i])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_no_leakage_later_rows_never_change_earlier_features(seed):
    df = make_timeline(seed)
    full = all_features(df)
    cut = int(np.quantile(df["minute"], 0.6))
    past = df["minute"].to_numpy() <= cut

    truncated = all_features(df[past].reset_index(drop=True))                    # later rows removed
    pd.testing.assert_frame_equal(truncated, full[past].reset_index(drop=True))

    edited = df.copy()                                                            # later rows changed completely
    rng = np.random.default_rng(99)
    edited.loc[~past, "amount"] = rng.uniform(-100, 5000, (~past).sum())
    edited.loc[~past, "merchant"] = rng.integers(0, 15, (~past).sum())
    edited.loc[~past, "error"] = True
    pd.testing.assert_frame_equal(all_features(edited)[past], full[past])


def test_features_ignore_the_transaction_itself():
    df = make_timeline(3)
    full = all_features(df)
    edited = df.copy()
    i = len(df) // 2
    edited.loc[i, ["amount", "error"]] = [9_999.0, True]
    f = all_features(edited)
    for col in ["count_24h", "spend_1h", "spend_24h", "errors_24h", "n_prev", "secs", "hour_share"]:
        assert f[col].iat[i] == full[col].iat[i] or (np.isnan(f[col].iat[i]) and np.isnan(full[col].iat[i])), col


def test_window_start_respects_card_boundaries():
    card = np.array([1, 1, 2, 2])
    minute = np.array([0, 10, 10, 11])
    key = F.window_key(card, minute)
    assert list(F.count_in_window(key, DAY)) == [0, 1, 0, 1]                      # card 2 does not see card 1


def test_haversine_known_distances():
    assert F.haversine_km(51.5074, -0.1278, 48.8566, 2.3522) == pytest.approx(343.5, abs=1.0)   # London - Paris
    assert F.haversine_km(40.0, -75.0, 40.0, -75.0) == 0
    assert F.haversine_km(10, 20, 30, 40) == pytest.approx(F.haversine_km(30, 40, 10, 20))
