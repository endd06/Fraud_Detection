# 4 · Modelling

Models are compared on the **validation** split (Nov 2017 – Oct 2018). The **test** split (Nov 2018 – Oct 2019)
is not loaded until one final evaluation at the end. Main measure (M1): share of fraud caught when the top 0.5%
most suspicious transactions are flagged; also precision and PR-AUC. Decisions in [DECISIONS.md](../DECISIONS.md).

| Notebook | What | Decisions | Validation result |
|---|---|---|---|
| `30_baseline.ipynb` | random score, one-line rule, first gradient-boosted model, input importance | M1–M5 | rule 54.1%, model 56.8%, with batch-2 features 59.9% of fraud caught at 0.5% alerts |

Trained models are saved to `data/models/` (`baseline_hgb.joblib`, `baseline_hgb_batch2.joblib`; not tracked in
git). Results vary by up to 71 fraud rows at 0.5% alerts between random training samples (M5 stability check).
