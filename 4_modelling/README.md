# 4 · Modelling

Models are compared on the **validation** split (Nov 2017 – Oct 2018). The **test** split (Nov 2018 – Oct 2019)
is not loaded until one final evaluation at the end. Main measure (M1): share of fraud caught when the top 0.5%
most suspicious transactions are flagged; also precision and PR-AUC. Decisions in [DECISIONS.md](../DECISIONS.md).

| Notebook | What | Decisions | Validation result |
|---|---|---|---|
| `30_baseline.ipynb` | random score, one-line rule, first gradient-boosted model, input importance | M1–M5 | rule 54.1%, model 56.8%, with batch-2 features 59.9% of fraud caught at 0.5% alerts |
| `31_tuning.ipynb` | more training rows, regularization, fixed number of trees, average of 3 models | M6–M8 | 66.3% of fraud caught at 0.5% alerts, PR-AUC 0.39; spread between samples about 6 fraud rows |
| `32_feature_batch3.ipynb` | M8 setup retrained with the batch-3 features | M9 | 74.7% of fraud caught at 0.5% alerts, PR-AUC 0.48 |

Trained models are saved to `data/models/` (not tracked in git). Current best: `tuned_hgb_avg3_batch3.joblib`,
three models whose `decision_function` scores are averaged (M8, M9). Shared code is in `fraudlib/modelling.py`.
