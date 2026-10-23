# 3 · Features (next stage)

Feature engineering on `data/cleaned/`. Planned groups (see the EDA and the discussion in DECISIONS.md):

- **Card-relative behaviour:** amount vs the card's usual spend, first visit to a merchant
- **Velocity:** transactions and spend per card over the last 1 h / 24 h / 7 days; time since the previous transaction
- **Location and channel:** `channel` (decision T4), location relative to the cardholder's home state
- **Merchant context:** category, historical rates computed from past data only (no leakage)
- **Authorisation errors:** recent error counts per card

Each feature notebook will follow the same pattern: one decision ID per feature group in `DECISIONS.md`.
