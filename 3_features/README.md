# 3 · Features

Feature engineering on `data/cleaned/`. Every feature uses only a card's **earlier** transactions (no leakage), and
is checked on the train split only. Output: `data/features/transactions_features.parquet`, one row per transaction,
keyed by `tx_id`, with `split` and `is_fraud`. Each feature has a decision ID in [DECISIONS.md](../DECISIONS.md).

| Notebook | Features | Decisions | Status |
|---|---|---|---|
| `20_card_behaviour.ipynb` | `outside_home_state`, `secs_since_prev_tx`, `tx_count_24h`, `first_time_merchant`, `amount_vs_usual` | F1–F4 | done |

Possible next batch (not decided):

- **Location:** distance in km from the customer's home to the merchant ZIP
- **Velocity:** more windows (1 h, 7 days) and spend totals per window
- **Authorisation errors:** recent error counts per card (card testing)
- **Time habits:** hour of day compared with the card's usual hours
