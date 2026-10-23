# Archive

Superseded work, kept for reference only. Nothing in the current workflow uses these files, and they are not
expected to run from here: paths refer to the old layout.

| Folder | What it was | Replaced by |
|---|---|---|
| `dashboard_pipeline/` | First iteration: an interactive Dash dashboard fed by `src/ingest.py` and `src/analysis.py` (precomputed aggregates in `artifacts/`). Its analysis included interpretations and recommendations. | `1_eda/` (objective EDA notebooks) and `reports/` |
| `eda_single_notebook/` | The EDA as one notebook covering all tables | `1_eda/00–04` (one notebook per dataset) |

`data/processed/` (outside git) holds the Parquet files written by the archived `ingest.py`; the current workflow
reads the raw CSVs directly.
