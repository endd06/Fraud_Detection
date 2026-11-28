# 3 · Features

Feature engineering on `data/cleaned/`. Every feature uses only a card's **earlier** transactions (no leakage), and
is checked on the train split only. Output: `data/features/transactions_features.parquet`, one row per transaction,
keyed by `tx_id`, with `split` and `is_fraud`. Each feature has a decision ID in [DECISIONS.md](../DECISIONS.md).

| Notebook | Features | Decisions | Status |
|---|---|---|---|
| `20_card_behaviour.ipynb` | batch 1: `outside_home_state`, `secs_since_prev_tx`, `tx_count_24h`, `first_time_merchant`, `amount_vs_usual` | F1–F4 | done |
| | batch 2: `first_time_mcc`, `distance_from_home_km`, `spend_1h`, `spend_24h` | F5–F7 | done |

Possible next batch (not decided):

- **Location:** distance from the card's previous purchase location
- **Spend vs usual:** recent spend relative to the card's usual daily spend
- **Authorisation errors:** recent error counts per card (card testing)
- **Time habits:** hour of day compared with the card's usual hours
