# 4 · Modelling

Models are compared on the **validation** split (Nov 2017 – Oct 2018). The **test** split (Nov 2018 – Oct 2019)
is not loaded until one final evaluation at the end. Main measure (M1): share of fraud caught when the top 0.5%
most suspicious transactions are flagged; also precision and PR-AUC. Decisions in [DECISIONS.md](../DECISIONS.md).

| Notebook | What | Decisions | Validation result |
|---|---|---|---|
| `30_baseline.ipynb` | random score, one-line rule, first gradient-boosted model, input importance | M1–M5 | rule 54.1%, model 56.8%, with batch-2 features 59.9% of fraud caught at 0.5% alerts |
| `31_tuning.ipynb` | more training rows, regularization, fixed number of trees, average of 3 models | M6–M8 | 66.3% of fraud caught at 0.5% alerts, PR-AUC 0.39; spread between samples about 6 fraud rows |
| `32_feature_batch3.ipynb` | M8 setup retrained with the batch-3 features | M9 | 74.7% of fraud caught at 0.5% alerts, PR-AUC 0.48 |
| `33_xgboost_gpu.ipynb` | XGBoost on the GPU vs the M9 model; training time | M10 | groups A / B: 1,689 / 1,668 fraud caught at 0.5% alerts (M9: 1,669 / 1,657), PR-AUC 0.52 / 0.50; 5× faster |
| `34_final_test.ipynb` | final model (train + validation) scored once on the test year; why test beats validation | M11 | test: 92.5% of fraud caught at 0.5% alerts, PR-AUC 0.78 (train-only model: 76.3%) |
| `35_customer_card_data.ipynb` | customer and card inputs one group at a time; why swipe/chip hurts; all train rows vs samples | M12–M13 | no gain: inputs not added, sampled training kept (swipe/chip −1,224 fraud rows caught) |
| `36_walk_forward.ipynb` | 12 one-year windows, each scored by a model trained on earlier data only; all history vs last 3 years | M14–M15 | median 92% of fraud caught at 0.5% alerts, lowest 72%; all history beats a 3-year window in 9 of 12 years |
| `37_model_comparison.ipynb` | logistic regression, random forest, MLP, LightGBM, XGBoost, Isolation Forest on the 12 walk-forward windows | M16–M17 | XGBoost best in all 12 (86.4% pooled); LightGBM 85.7%, MLP 83.2%, random forest 70.6%, logistic regression 68.2%, Isolation Forest 21.3% |
| `38_explanations.ipynb` | SHAP explanations of the final model on the test year: importance, direction, three example transactions | M18 | shop type, distance from home, unusual hour, channel and first visit push most; contributions computed on the CPU (GPU values did not add up) |
| `39_business_impact.ipynb` | test year in dollars, card blocking and review delay; total cost (reviews + lost fraud) by alert level, level chosen on validation | M19–M20 | 94.9% of fraud dollars caught, 98.5% stopped with blocking; at $5 per review 0.16% alerts cost $23k on test vs $46k at 0.5% |
| `40_forecasting.ipynb` | one-month-ahead forecasts of transactions and fraud (144 months, rolling origin); daily review workload on the test year | M21–M22 | transactions: Holt-Winters 0.5% error; fraud: best is last month's value, 30% error; 7.5 alerts a day, 15 on a busy day |
| `41_drift_monitoring.ipynb` | monthly drift checks 2008–2019 (inputs, fraud mix, model health); keep vs retrain once vs retrain monthly after the 2017 switch | M23–M24 | input drift never fires, fraud-mix PSI 18 in Nov 2017; monthly retraining 90.5% vs 75.3% |

Trained models are saved to `data/models/` (not tracked in git). Final model: `final_xgb_avg3.joblib`, three
XGBoost models trained on train + validation whose log-odds scores are averaged (`xgb_score` in
`fraudlib/modelling.py`; M10, M11). The test split has now been used; later changes cannot be judged on it. Shared code is in `fraudlib/modelling.py`.
