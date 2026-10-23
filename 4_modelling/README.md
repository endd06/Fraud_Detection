# 4 · Modelling (later stage)

Planned approach:

- **Split:** time-based train / validation / test inside the labelled period; the unlabelled hold-out (decision T3)
  is used for scoring only.
- **Model:** supervised gradient boosting (e.g. LightGBM) with class weighting for the 0.12% fraud rate.
- **Evaluation:** precision–recall AUC and recall at a fixed alert rate, not accuracy.
