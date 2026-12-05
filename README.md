# Credit-card fraud detection

Building a model to classify fraudulent card transactions using the IBM synthetic credit-card dataset: 24.4M
transactions, 2,000 customers, 6,146 cards, 1991–2020. The project is organised as numbered stages, and within
each stage one dataset at a time, transactions first. Every decision that changes the data is recorded in
[DECISIONS.md](DECISIONS.md).

## Workflow

```mermaid
flowchart LR
    raw[("data/<br/>raw CSVs<br/>(read-only)")] --> eda["1_eda<br/>00 overview<br/>01–04 per dataset"]
    eda -->|checklists| rep["reports/<br/>data-quality PDFs"]
    eda -->|findings| dec["DECISIONS.md"]
    dec --> clean["2_cleaning<br/>10–13 per dataset<br/>14 link & finalise"]
    raw --> clean
    clean --> cleaned[("data/cleaned/<br/>cleaned tables<br/>+ cleaning log")]
    cleaned --> feat["3_features<br/>20 card behaviour"] --> model["4_modelling<br/>30 baseline<br/>31 tuning<br/>32 batch 3<br/>33 XGBoost GPU<br/>34 final test"]
```

| Stage | Folder | What happens | Status |
|---|---|---|---|
| 1. Explore | `1_eda/` | Objective checks per dataset (criteria + exact counts), no judgements or changes. `00_overview` covers the schema, the ERD and cross-table checks, and compiles all checklists. | done |
| 2. Decide | `DECISIONS.md`, `reports/` | Plain-language issue reports per dataset; each cleaning decision logged with its evidence and reasoning | ongoing |
| 3. Clean | `2_cleaning/` | One notebook per dataset applies the decided steps; `14_link_and_finalise` carries removals across linked tables and writes `data/cleaned/`; `15_train_test_split` adds the time-based `split` column | done: transactions T1–T11, users U1–U5, cards C1–C4, user0 file excluded (Z1), split (P5) |
| 4. Features | `3_features/` | Per-card behaviour features from past rows only; writes `data/features/` | batches 1–3 done: F1–F10 (location, velocity, novelty, amount and spend vs usual, failed attempts, time of day) |
| 5. Model | `4_modelling/` | Rule vs model on validation (test kept for the end) | done (M1–M11): final model tested once on the test year, 92.5% of fraud caught at 0.5% alerts (see caveat below) |

## Repository layout

```
├── README.md            this file
├── DECISIONS.md         decision log (evidence → decision → why → where implemented)
├── requirements.txt
├── fraudlib/            shared code: eda.py (paths, theme, loaders, checks), cleaning.py (log, I/O, link keys),
│                        modelling.py (model inputs, sampling, fitting, measures)
├── 1_eda/               00_overview … 04_user0_file  (+ outputs/ checklists)
├── 2_cleaning/          10_clean_transactions … 14_link_and_finalise, 15_train_test_split
├── 3_features/          20_card_behaviour
├── 4_modelling/         30_baseline, 31_tuning, 32_feature_batch3, 33_xgboost_gpu, 34_final_test
├── reports/             data-quality PDFs + build_reports.py
├── tools/               make_excel_extract.py (Excel-sized views of the transactions)
├── archive/             superseded work kept for reference (dashboard pipeline, single EDA notebook)
└── data/                raw CSVs, cleaned/, features/, models/, samples/  (not tracked in git)
```

## How to run

```bash
python -m pip install -r requirements.txt
```

1. **EDA:** run `1_eda/01`–`04` (any order), then `1_eda/00_overview`, which compiles their checklists.
   `01_transactions` takes about 2.5 min and needs about 4.5 GB of RAM; the others take seconds to about 1 min.
2. **Reports:** run `python reports/build_reports.py` (uses the EDA checklists).
3. **Cleaning:** run `2_cleaning/10`–`13` (any order), then `14_link_and_finalise`, then `15_train_test_split`
   (re-run 15 whenever 14 is re-run: 14 rewrites the final files without the `split` column). Outputs and
   `cleaning_log.csv` go to `data/cleaned/`.
4. **Features:** run `3_features/20_card_behaviour` (about 2 min, about 9 GB of RAM) after step 3; it writes
   `data/features/transactions_features.parquet`.
5. **Modelling:** run `4_modelling/30_baseline` (about 2 min), then `31_tuning` (about 18 min), then
   `32_feature_batch3` (about 18 min), then `33_xgboost_gpu` (about 12 min; needs an NVIDIA GPU),
   then `34_final_test` (about 6 min), after step 4.
6. **Excel view (optional):** `python tools/make_excel_extract.py` writes `data/samples/transactions_explore.xlsx`.

All notebooks are saved with their outputs, so results can be read without re-running.

## Key facts so far

- **Fraud is rare:** 0.12% of transactions (29,757).
- **Fraud labels stop on 27 Oct 2019:** those later rows are held out as unlabelled (decision T3).
- **Split by time (P5):** train to Oct 2017 (24,924 fraud), validation Nov 2017 – Oct 2018 (2,217),
  test Nov 2018 – Oct 2019 (2,616).
- **Every null is structural:** they mark online or foreign merchants, or "no error".
- **The User0 file** is an exact copy of User 0's rows in the main file.
- **Strongest feature so far (F3):** a card's first visit to a merchant is 12.7× as likely to be fraud (train split).
- **Baseline (M3, M5):** flagging the 0.5% most suspicious validation transactions catches 56.8% of fraud
  (one-line rule: 54.1%), 59.9% with the batch-2 features.
- **Tuned (M6–M8):** regularized trees, averaged over 3 models: 66.3% of fraud caught at 0.5% alerts, PR-AUC
  0.39 (was 0.20); at 0.1% alerts about half of the flagged transactions are fraud. Results now vary by about 6
  fraud rows between random training samples (was up to 91).
- **Batch 3 (M9):** with failed-attempt, time-of-day and spend-vs-usual features: 74.7% of fraud caught at 0.5%
  alerts, PR-AUC 0.48; at 0.1% alerts 56% of the flagged transactions are fraud.
- **XGBoost on the GPU (M10):** same or better on every measure (PR-AUC 0.50–0.52) and 5× faster to train
  (23 s vs 119 s per model).
- **Final test (M11):** trained on train + validation, the model catches **92.5%** of test-year fraud at 0.5% alerts
  (2,419 of 2,616), precision 28%; at 0.1% alerts 87% of flagged transactions are fraud. **Caveat:** fraud changed
  from mostly online to mostly abroad in Nov 2017, and the test year continues that type, which the model learned
  from the validation year. Trained without that year it scores 76% on the test year, as on validation: for a
  type of fraud new to the model, expect about 75%.
