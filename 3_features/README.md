# 3 · Features

Feature engineering on `data/cleaned/`. Every feature uses only a card's **earlier** transactions (no leakage), and
is checked on the train split only. Output: `data/features/transactions_features.parquet`, one row per transaction,
keyed by `tx_id`, with `split` and `is_fraud`. Each feature has a decision ID in [DECISIONS.md](../DECISIONS.md).

| Notebook | Features | Decisions | Status |
|---|---|---|---|
| `20_card_behaviour.ipynb` | batch 1: `outside_home_state`, `secs_since_prev_tx`, `tx_count_24h`, `first_time_merchant`, `amount_vs_usual` | F1–F4 | done |
| | batch 2: `first_time_mcc`, `distance_from_home_km`, `spend_1h`, `spend_24h` | F5–F7 | done |
| | batch 3: `errors_24h`, `credential_errors_24h`, `hour`, `hour_share`, `spend_24h_vs_usual` | F8–F10 | done |
| | batch A: customer finances, card type / brand / limit / age, amount vs limit, `use_chip` (not used by the model, see M12) | F11–F13 | done |

Possible next batch (not decided):

- **Location:** distance from the card's previous purchase location
- **Calendar:** day of week, compared with the card's usual days
