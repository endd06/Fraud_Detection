"""Small EDA and cleaning helpers used across the notebooks."""
import pandas as pd

from fraudlib.cleaning import card_key
from fraudlib.eda import classify, luhn_ok


def test_card_key_is_unique_per_user_and_card():
    users = pd.Series([0, 0, 1, 1999])
    cards = pd.Series([0, 1, 0, 8])
    keys = card_key(users, cards)
    assert list(keys) == [0, 1, 100, 199_908] and keys.is_unique


def test_luhn():
    assert luhn_ok(4111111111111111)          # standard test card number
    assert not luhn_ok(4111111111111112)


def test_classify_patterns():
    assert classify("123") == "integer"
    assert classify("-1.5") == "decimal"
    assert classify("$12.30") == "currency"
    assert classify("07/2019") == "month/year"
    assert classify("13:05") == "time HH:MM"
    assert classify("Yes") == "yes/no flag"
    assert classify("Rome") == "other"
