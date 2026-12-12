"""Shared code for the fraud-detection project.

* fraudlib.eda       paths, chart theme, raw-data loaders, EDA check registry and helpers
* fraudlib.cleaning  cleaning log, stage/final table I/O, link keys (builds on fraudlib.eda)
* fraudlib.features  card-behaviour features from each card's earlier transactions (3_features)
* fraudlib.modelling model inputs, training samples, XGBoost fit / score, main measure (4_modelling)
* fraudlib.compare   other model families behind one interface (37_model_comparison)

Notebooks add the project root to sys.path and import from here, e.g. ``from fraudlib.eda import *``.
"""
