# Credit-card fraud detection

[![tests](https://github.com/endd06/Fraud_Detection/actions/workflows/tests.yml/badge.svg)](https://github.com/endd06/Fraud_Detection/actions/workflows/tests.yml)

An end-to-end fraud-detection project on **24.4 million card transactions** (IBM synthetic data, 1991–2020): exploratory
analysis, cleaning, behavioural feature engineering, and a gradient-boosted model trained on the GPU, evaluated
once on a year of data it had never seen. Every step that changes the data or the model is recorded with its
evidence in a [decision log](DECISIONS.md) (63 decisions).

> **Result:** flagging the **0.5%** most suspicious transactions of the held-out test year catches **92.5% of all
> fraud** (2,419 of 2,616 cases). At 0.1% alerts, **87%** of the flagged transactions are fraud.
> Tested the same way on each of the 12 years 2008–2019 (walk-forward), it catches a median **92%**, and
> 72–76% in the years when fraud changes (see [the caveat](#the-caveat-fraud-changes-over-time)).
> In money: with cards blocked at the first caught fraud, **98.5% of fraud dollars** are stopped, and choosing the
> alert level by cost halves the yearly bill (reviews plus lost fraud) compared with a fixed 0.5%.
> Retraining every month keeps it there when fraud changes (90.5% vs 75.3% for a model left unchanged).

![Fraud caught vs share of transactions flagged, test year](reports/figures/2_test_curve.png)

**Try it:** a [demo app](demo/) scores real test-year transactions with the final model and shows why each one was
flagged; change any input and watch the score move. Runs without the dataset:

```bash
pip install -r demo/requirements.txt
streamlit run demo/app.py
```

![Demo app](reports/figures/11_demo.png)

What the model is for, how well it works and where it stops working: the one-page [model card](MODEL_CARD.md).

## The problem

Only **0.12%** of transactions are fraud (29,757 of 24.4M). A model that answers "never fraud" is 99.88% accurate
and useless, so accuracy is not the measure. The question a fraud team asks is: *if we can review a fixed number of
transactions, how much of the fraud is among them?* The main measure here is the **share of fraud caught when the
top 0.5% most suspicious transactions are flagged**, plus precision and PR-AUC.

## Approach

| Stage | What was done | Where |
|---|---|---|
| **1. Explore** | Objective checks per table (explicit criteria, exact counts, no judgements), an ERD, cross-table checks, an interactive world map of transactions and fraud hotspots, and a plain-language data-quality PDF per table | [`1_eda/`](1_eda), [`reports/`](reports) |
| **2. Clean** | 25 decisions: proper types, a channel column (online / in person in the US / abroad), ISO country codes, error flags, privacy (names, card numbers and CVVs dropped). **No rows removed**; removals would cascade users → cards → transactions | [`2_cleaning/`](2_cleaning) |
| **3. Split by time** | Train to Oct 2017 · validation Nov 2017 – Oct 2018 · test Nov 2018 – Oct 2019 · transactions after the last fraud label (27 Oct 2019) held out as unlabelled. Fraud comes in bursts, so a random split would overstate results | `15_train_test_split` |
| **4. Features** | 13 decisions. Behaviour features built **only from the card's earlier transactions** (checked against a brute-force re-implementation): first visit to a merchant or shop type, amount and 24-hour spend vs the card's usual, distance from home, time since the previous transaction, unusual hour for the card, recent failed attempts. Customer and card data (income, credit score, card type, credit limit, chip use) without protected characteristics or information from after the transaction | [`3_features/`](3_features) |
| **5. Model** | One-line rule baseline → gradient-boosted trees → tuning for **stability** (results varied by up to 91 fraud cases between random training samples; now about 6) → XGBoost on the GPU (5× faster) → one final test → customer and card data and all 20M training rows tested (no gain) → walk-forward evaluation over 12 years → comparison with 5 other model families → per-transaction explanations (SHAP) | [`4_modelling/`](4_modelling) |

## Results

Each step was measured on the validation year before moving on:

![Progress across stages on the validation year](reports/figures/1_progress.png)

| Final test (Nov 2018 – Oct 2019) | 0.1% alerts | 0.5% alerts | 1% alerts | 2% alerts |
|---|---|---|---|---|
| Share of all fraud caught | 56.4% | **92.5%** | 96.7% | 98.7% |
| Share of flagged transactions that are fraud | **86.5%** | 28.4% | 14.8% | 7.6% |

PR-AUC on the test year: 0.78. Fraud caught was 90–95% in every quarter of the test year.

### Walk-forward: twelve test years instead of one

One test year is a single number. Here every year from Nov 2007 to Oct 2019 is scored by a model trained only on
the data before it, with a 95% range from resampling cards (fraud comes in bursts on a few cards, so resampling
transactions would overstate certainty).

![Walk-forward results per year](reports/figures/5_walk_forward.png)

- **Typical year:** median **92%** of fraud caught at 0.5% alerts; all 25,435 fraud cases pooled: 86.5%.
- **Weak years:** 2007–09 (72–76%) and 2017–18 (75%), the year fraud switched type. The one-line rule catches a
  median 35%.
- **Keep the history:** a model trained on only the last 3 years caught **6%** in 2017–18, because those years had
  no fraud abroad; the full history still contains the 2009–2011 fraud abroad. Retraining should use all
  earlier years ([`36_walk_forward`](4_modelling/36_walk_forward.ipynb)).

### Why XGBoost: six model families compared

Every model gets the same 25 inputs and the same training rows in all 12 walk-forward years
([`37_model_comparison`](4_modelling/37_model_comparison.ipynb)):

![Model comparison over 12 walk-forward years](reports/figures/6_model_comparison.png)

XGBoost catches the most fraud in **all 12 years**; LightGBM and a small neural network are close behind. Random
forest and logistic regression trail by 16–18 points. An **Isolation Forest**, which never sees the fraud labels,
catches only 21%: most fraud here does not look unusual in general, only unusual *for that card*, and that is
what the supervised models learn from the labels. (XGBoost's settings were tuned earlier; the others use common
defaults, so the small gaps could close with tuning.)

### The caveat: fraud changes over time

The validation year (75.2%) was one of the weak years. The reason is a change in the data, not a leak: in late
2017, fraud switched from mostly **online** to almost entirely **in person abroad**.

![Channel of fraud transactions per year](reports/figures/3_fraud_type_shift.png)

The final model was trained up to Oct 2018, so it learned the new type of fraud, and the test year continued it.
The same model trained only up to Oct 2017 catches **76.3%** of the test year's fraud, in line with validation. In
earlier years, adding the most recent year to training did not raise scores. The walk-forward results above
give the honest expectation: about 90% in a typical year, about 75% in a year when fraud changes form. In
practice, that calls for monitoring the fraud mix and retraining regularly on all history.

### What did not help, and why

Customer and card data (income, credit score, card type, credit limit) and training on all 20 million normal
transactions instead of samples added nothing beyond the noise. Two inputs made the model much worse:
**swipe vs chip** (−1,224 of 2,217 fraud cases caught) and **card age** (−253). Chip cards start in 2015, and
before late 2017 chip transactions were rarely fraud (0.017%). The new type of fraud is mostly read by chip
(0.166% in the validation year), so the model learned "chip = safe" just before it stopped being true. Card age
grows with the calendar and acts as a stand-in for time. Both were left out
([`35_customer_card_data`](4_modelling/35_customer_card_data.ipynb)).

### What the model relies on

![Input importance of the final model](reports/figures/4_feature_importance.png)

Measured with SHAP values ([`38_explanations`](4_modelling/38_explanations.ipynb)): each score is split into one
push per input, and the pushes add up exactly to the score. Shop type matters most, then distance from home (an
empty distance means online or abroad), an unusual hour for the card, channel, a first visit to the merchant and the
hour. The error flags push close to zero.

### Why a transaction was flagged

The same method explains single decisions. Three test-year transactions, chosen by a fixed rule:

![Three transactions explained](reports/figures/7_example_explanations.png)

- **Caught fraud:** a first visit to a discount store (shop type 5310) in Rome; shop type and "abroad" push it
  into the top 0.08%.
- **Missed fraud:** $14.06 at a fast-food restaurant (5814) in Rome; abroad and an unusual hour push up, but the small
  amount and a familiar kind of shop keep it just outside the 0.5% alert budget (top 0.9%).
- **False alarm:** a jewellery shop (5094) in Lisbon at 3.5× the card's usual daily spend; it looks exactly like the
  fraud of that year. A reviewer would see why it was flagged and could clear it quickly.

The "all other inputs + baseline" bar is mostly the baseline: fraud is rare, so every score starts far below the
alert level. The contributions were computed on the CPU: on the GPU they did not add up to the score (gaps up to
2.8), which an automatic check caught.

### In dollars: what the model saves

Counting transactions treats a $2 test charge like a $500 purchase, so the test year is also measured in money
([`39_business_impact`](4_modelling/39_business_impact.ipynb)). Assumed handling: a flagged fraud transaction is
declined and the card blocked; a reviewer clears false alarms at **$5 per alert**.

- At 0.5% alerts (23 per day) the model catches **94.9% of fraud dollars**: the fraud it misses is small (median
  $19.60 vs $37.51).
- Fraud comes in bursts (a median 9 transactions over 12 days per card). Blocking the card at the first caught fraud
  stops **98.5%** of the year's $222,129 of fraud. Speed matters: if the block only happens after 1 hour it is
  84.5%, after 24 hours 76.5%.
- **Choosing the alert level by cost.** Beyond about 0.2%, extra alerts mostly find cards that are already blocked,
  so reviews cost more than they save. Choosing the cheapest level on the validation year gives **0.16%**. On the
  test year that costs **$23,104** in total (reviews plus lost fraud), against $46,004 at a fixed 0.5% and
  $222,129 with no model. The best level in hindsight would have cost $22,772.

![Total cost by alert level, test year](reports/figures/8_business_impact.png)

The chosen level depends on the review cost: 0.40% at $1 per review, 0.10% at $10, 0.063% at $25. For every review
cost tried, the level chosen on the previous year costs 1.5–11% more than the best level in hindsight.

### Forecasting: volume and review workload

Can the team plan ahead? Each month from Nov 2007 to Oct 2019 was forecast one month ahead from earlier months only
([`40_forecasting`](4_modelling/40_forecasting.ipynb)).

![Transaction volume vs fraud forecasts](reports/figures/9_forecasting.png)

- **Transaction volume is easy:** Holt-Winters misses by **0.5%** on average (worst month 4.5%).
- **Fraud volume is not:** fraud comes in waves that start and stop without warning (39 of 144 months had none). The
  best forecast is simply last month's value, which is wrong by 30% on average and always a month late at the turns.
- **Workload:** at the cost-based alert level (0.16%), the test year averages **7.5 alerts a day**, but 15 on a
  busy day (90th percentile) and 25 at most. Alerts on normal transactions are a steady 2 a day; the rest is fraud,
  so the workload rises exactly when fraud does. Plan a steady base plus a buffer of about 2× the average, and
  update it weekly. Fraud clusters on certain weekdays, but which weekdays changes every year.

### Drift monitoring: would we have seen 2017 coming?

A model deployed in Nov 2017 would have met a new kind of fraud on day one. Three monthly checks were tested on
2008–2019 ([`41_drift_monitoring`](4_modelling/41_drift_monitoring.ipynb)), with fraud labels assumed to arrive
one month late (chargebacks):

- **Input drift on all transactions never fired** (largest PSI 0.008 in 142 months, even in Nov 2017). Fraud is
  0.1% of transactions, so a change in fraud does not move the overall data.
- **Fraud-mix drift fired immediately:** the channel mix of Nov 2017's fraud vs the previous year scores a PSI of
  **18** (alarm level 1.0). The same check also flags the 2009 change behind the weakest walk-forward year.
- **Before labels arrive**, the share of alerts abroad rose from about 11% to 28% within two months: an early hint.

Acting on it matters more than detecting it:

![Keep vs retrain after the 2017 switch](reports/figures/10_drift_retraining.png)

Retraining once on the first month of new fraud barely helps (77.1% vs 75.3% caught). **Retraining every month** on
all labels available climbs back above 90% within 9 months: **90.5%** over Jan 2018 – Oct 2019, and 94.3% in the
second year. A retrain takes about 75 seconds on the GPU.

## Limitations and next steps

- **Synthetic data.** The patterns (for example the sharp 2017 switch) come from a generator. They show the method
  working, not real-world fraud rates.
- **Labels.** Monitoring and monthly retraining assume fraud labels arrive within a month; slower or incomplete
  labels (unreported fraud) would weaken both.
- **Costs.** The dollar figures leave out the customer's inconvenience from a blocked card or a false alarm, and
  chargeback fees. Total fraud is small ($222,129 in the test year) because the data covers only 2,000 customers.

## Workflow and repository

```mermaid
flowchart LR
    raw[("data/<br/>raw CSVs<br/>(read-only)")] --> eda["1_eda<br/>00 overview<br/>01–04 per dataset"]
    eda -->|checklists| rep["reports/<br/>data-quality PDFs"]
    eda -->|findings| dec["DECISIONS.md"]
    dec --> clean["2_cleaning<br/>10–13 per dataset<br/>14 link & finalise<br/>15 split"]
    raw --> clean
    clean --> cleaned[("data/cleaned/")]
    cleaned --> feat["3_features<br/>20 card behaviour"] --> model["4_modelling<br/>30 baseline … 34 final test"]
```

```
├── README.md            this page
├── DECISIONS.md         decision log: evidence → decision → why → alternatives → where implemented
├── MODEL_CARD.md        intended use, performance, limitations and monitoring of the final model
├── fraudlib/            shared code: eda.py, cleaning.py, features.py, modelling.py, compare.py
├── tests/               pytest suite, run by GitHub Actions on every push (.github/workflows/tests.yml)
├── 1_eda/               00_overview … 04_user0_file  (+ outputs/ checklists)
├── 2_cleaning/          10_clean_transactions … 14_link_and_finalise, 15_train_test_split
├── 3_features/          20_card_behaviour
├── 4_modelling/         30_baseline, 31_tuning, 32_feature_batch3, 33_xgboost_gpu, 34_final_test,
│                        35_customer_card_data, 36_walk_forward,
│                        37_model_comparison, 38_explanations, 39_business_impact,
│                        40_forecasting, 41_drift_monitoring
├── reports/             data-quality PDFs, project summary, figures/ (+ the scripts that build them)
├── demo/                Streamlit app: score and explain test-year transactions (model + 243 examples included)
├── tools/               make_excel_extract.py (Excel-sized views of the transactions)
└── data/                raw CSVs and all generated data (not tracked in git)
```

All notebooks are saved with their outputs, so the results can be read on GitHub without running anything.

## Tests

`pip install pytest`, then `pytest`: 23 tests in a few seconds, no dataset needed. GitHub Actions runs them on every push.

- **No leakage:** each behaviour feature is checked against a slow, literal re-implementation of its definition on
  synthetic card timelines, and removing or rewriting *later* transactions must leave every earlier feature value
  unchanged. Planting a bug that looks at the future, or counts the transaction itself, makes these tests fail.
- **Modelling code:** the main measure, training samples (all fraud, the right share of normal rows, reproducible),
  XGBoost fitting and score averaging.
- **Demo:** the shipped model reproduces the project's scores, every explanation adds up to its score, and the app
  runs through every group without errors.

The feature code lives in `fraudlib/features.py`; moving it there from the notebook left all 29 columns of the
feature file identical.

## How to run

Tested with Python 3.13 on Windows, 16 GB of RAM. `33_xgboost_gpu` and `34_final_test` need an NVIDIA GPU (XGBoost
with CUDA). Run notebooks in VS Code or Jupyter (`pip install jupyter`).

```bash
python -m pip install -r requirements.txt
```

Download the dataset (see below) into `data/`, then run in order:

1. **EDA:** `1_eda/01`–`04` (any order), then `1_eda/00_overview`. `01_transactions` takes about 2.5 min and 4.5 GB of RAM.
2. **Reports:** `python reports/build_reports.py` (data-quality PDFs).
3. **Cleaning:** `2_cleaning/10`–`13` (any order), then `14_link_and_finalise`, then `15_train_test_split`.
   Re-run 15 whenever 14 is re-run: 14 rewrites the final files without the `split` column.
4. **Features:** `3_features/20_card_behaviour` (about 2.5 min, about 12 GB of RAM).
5. **Modelling:** `4_modelling/30_baseline` (about 2 min), `31_tuning` (about 18 min), `32_feature_batch3` (about
   18 min), `33_xgboost_gpu` (about 12 min), `34_final_test` (about 6 min), `35_customer_card_data` (about 18 min,
   about 14 GB of RAM), `36_walk_forward` (about 14 min),
   `37_model_comparison` (about 16 min), `38_explanations` (about 2 min), `39_business_impact` (under 1 min), `40_forecasting` (under 1 min), `41_drift_monitoring` (about 35 min).
6. **Figures and summary:** `python reports/make_figures.py`, then `python reports/build_summary.py`.
7. **Demo files** (only after retraining): `python demo/build_demo_data.py` rewrites `demo/model/` and `demo/data/`.

## Data

IBM synthetic credit-card transactions by Erik Altman (IBM Research), described in *Synthesizing Credit Card
Transactions* ([arXiv:1910.03033](https://arxiv.org/abs/1910.03033)). It is available on Kaggle as
[Credit Card Transactions](https://www.kaggle.com/datasets/ealtman2019/credit-card-transactions)
(`credit_card_transactions-ibm_v2.csv`, `sd254_users.csv`, `sd254_cards.csv`, `User0_credit_card_transactions.csv`).
The data is not included in this repository and keeps its own licence terms. The code is under the
[MIT licence](LICENSE).
