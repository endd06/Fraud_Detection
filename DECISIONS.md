# Decision log

Each decision that shapes the data is recorded here: the evidence that prompted it, why, the alternatives
considered, and where it is implemented. Cleaning notebooks reference these IDs at each step.

**IDs:** `P` = project-wide · `T` = transactions · `U` = users · `C` = cards · `Z` = user0 file · `F` = features · `M` = modelling.
New decisions are appended; a decision that is later replaced is marked *superseded*, not deleted.

## Project-wide

| ID | Date | Decision | Why | Alternatives considered | Implemented in |
|---|---|---|---|---|---|
| P1 | 2026-10-15 | Raw files in `data/` are read-only; every derived file is reproducible from code | Results can always be traced back to and rebuilt from the source | Editing files in place (not reversible) | all notebooks / `fraudlib` |
| P2 | 2026-10-18 | The EDA stays objective: explicit criteria and exact counts, no judgements, no cleaning | Keeps findings separate from decisions; all decisions are made explicitly, here | An EDA with built-in recommendations (mixes facts and opinions) | `1_eda/` |
| P3 | 2026-10-19 | Work is organised per dataset, transactions first (EDA and cleaning) | Systematic, one table at a time; easier to follow and review | One notebook mixing all tables by topic | `1_eda/01–04`, `2_cleaning/10–13` |
| P4 | 2026-10-23 | Removals cascade down the links in one final step: user → their cards → their transactions; card → its transactions. Never upwards | Keeps linked datasets consistent whatever order the per-dataset notebooks run in | Removing linked rows inside each notebook (order-dependent, easy to miss a table) | `2_cleaning/14_link_and_finalise` |
| P5 | 2026-11-22 | Train / validation / test **by time** inside the labelled period: train < 2017-11-01; validation 2017-11-01 → 2018-10-31; test 2018-11-01 → 2019-10-27; the T3 hold-out is `unlabelled`. Stored as a `split` column on the final transactions tables | Fraud is bursty (55 frauds in 2011 vs 3,835 in 2010), so random splits overstate performance; full 12-month validation and test windows cover all seasons, and the test year is the most recent (2,616 fraud rows in test, 2,217 in validation) | Calendar-year split (validation 2018, test 2019 to 27 Oct): test only 10 months, 2,087 fraud rows | `15_train_test_split` |

## Transactions

| ID | Date | EDA evidence | Decision | Why | Alternatives considered | Implemented in |
|---|---|---|---|---|---|---|
| T1 | 2026-10-23 | No unique row key: 66 exact duplicate rows; no column set is unique (`1_eda/00_overview` §2.1) | Add `tx_id` = original row number | Every row stays traceable to the source file, through any later step | Key on a column combination (not unique) | `10_clean_transactions` step 1 |
| T2 | 2026-10-23 | `Is Fraud?` has 0 empty values; all rows are Yes/No (`1_eda/01_transactions` §5) | Check for and separate rows with an empty `Is Fraud?` (finds 0 rows) | Requested; kept as an explicit, logged check | – | `10_clean_transactions` step 2 |
| T3 | 2026-10-23 | No fraud label after 27 Oct 2019 although Jul–Oct 2019 each have 140+ (643,640 rows; `1_eda/01_transactions` §7) | Move rows dated after the last fraud label into an **unlabelled hold-out**, kept out of training *and* testing | These rows are likely unlabelled, not legitimate. As a test set they would score every correctly caught fraud as a false positive, so metrics would be wrong by an unknown amount | (a) use them as the test set: rejected for that reason; (b) keep them in training: teaches "recent = safe" | `10_clean_transactions` step 3 |
| T4 | 2026-10-23 | An empty ZIP covers online **and** 157,314 foreign in-person rows; `Merchant City = ONLINE` matches the empty-state rows exactly (`1_eda/01_transactions` §3.2) | Add `channel` ∈ {online, in_person_us, in_person_foreign} from the merchant fields (military codes AA/AE/AP count as US), plus three one-hot 0/1 columns | The empty-ZIP rule would mislabel foreign rows as online; foreign in-person is the riskiest group (4.2% fraud vs 0.02% US in-person) | (a) "ZIP empty ⇒ online": inaccurate; (b) from `Use Chip`: 7,601 'Chip' rows at ONLINE merchants; (c) binary flag only: hides the foreign group | `10_clean_transactions` step 4 |
| T5 | 2026-11-22 | `Merchant State` holds US state codes for US shops but country names for shops abroad; 157,326 rows are not US codes, incl. 12 military `AA` (`1_eda/01_transactions` §5.1); country Georgia (34 rows) vs state GA | Add `merchant_country` (ISO 3166-1 alpha-2; US state & military codes → `US`; Kosovo → `XK`) and `merchant_state` (US state code, US shops only) | `channel` only knows US vs not-US; fraud differs strongly by country (Italy 54%, Canada 0%); the state column enables 'outside home state' later. Standard codes keep names unambiguous | (a) full rename of `channel` to online/in-person + region codes: more change than needed; (b) fuzzy country matching: wrong results (AA → Estonia) | `10_clean_transactions` step 5 |
| T6 | 2026-11-22 | `Amount` is text with `$` (`"$134.09"`, refunds `"$-96.00"`); 1,244,683 negative and 20,213 zero amounts (`1_eda/01_transactions` §5.1) | Add numeric `amount`, `is_refund` (amount < 0) and `is_zero_amount` (amount = 0); keep all rows | Numbers are needed for every amount feature; refunds and zero amounts are flagged so spend features can exclude them, while refunds remain available as possible fraud | Dropping refunds / zero amounts: loses rows that can be fraud | `10_clean_transactions` step 6 |
| T7 | 2026-11-22 | Date/time spread over `Year`, `Month`, `Day`, `Time` (text HH:MM); all valid (`1_eda/01_transactions` §5.1) | Add one `timestamp` column (minute precision) | Needed for time-based splits and every time feature (velocity, time since previous transaction) | Keep separate columns only: every later step would rebuild the date | `10_clean_transactions` step 7 |
| T8 | 2026-11-22 | `Is Fraud?` is Yes/No text; 29,757 Yes, all in the labelled period (`1_eda/01_transactions` §5, §7) | Add `is_fraud` = 1/0 | Models need a numeric target | – | `10_clean_transactions` step 8 |
| T9 | 2026-11-22 | `Errors?` empty = no error (98.4%), otherwise comma-separated codes, 7 distinct (`1_eda/01_transactions` §5.1) | Add `has_error` and one 0/1 column per error code (`error_bad_cvv`, …) | Credential errors (bad CVV / card number / expiration) are linked to card testing; flags make each usable | One category column of code combinations (23 combos, sparse) | `10_clean_transactions` step 9 |
| T10 | 2026-11-22 | `Zip` is a decimal (`91750.0`), all whole numbers; empty for online and foreign shops (`1_eda/01_transactions` §2.4) | Add `merchant_zip` as 5-digit text | ZIP is a code, not a quantity; text keeps leading zeros (e.g. `01005`) and joins cleanly with ZIP data | Integer ZIP: drops leading zeros | `10_clean_transactions` step 10 |
| T11 | 2026-11-22 | 66 rows equal an earlier row in all 15 columns; none differ only in the label (`1_eda/01_transactions` §4) | Flag them (`is_exact_duplicate` = 1 for repeats), keep all rows | Minute-level times make real repeat purchases possible; flagging keeps the option to exclude them later | Delete the 66 repeats: irreversible guess about whether they are errors | `10_clean_transactions` step 11 |

## Users

| ID | Date | EDA evidence | Decision | Why | Alternatives considered | Implemented in |
|---|---|---|---|---|---|---|
| U1 | 2026-10-23 | No id column; links use row position, supported by every user's card count matching the cards file (`1_eda/00_overview` §2.3) | Add `user_id` = original row position | Removing or re-ordering user rows would otherwise re-assign cards and transactions to the wrong user | Keep relying on row position (breaks after any removal) | `11_clean_users` step 1 |
| U2 | 2026-11-22 | Income and debt are text with `$` (`"$59696"`); all values match `^\$\d+$` (`1_eda/02_users` §5) | Add `yearly_income`, `per_capita_income_zipcode`, `total_debt` as numbers | Numeric values are needed for any customer-level feature | – | `11_clean_users` step 2 |
| U3 | 2026-11-22 | `Birth Year` + `Current Age` = 2019 for 1,611 users and 2020 for 389, read in the EDA report as ages taken at different dates (`1_eda/02_users` §5) | Checked, no change: age on 2020-02-28 from birth year and month equals `Current Age` for all 2,000 users; keep `Current Age` | The 2019/2020 split is explained by birth months after February, so ages are consistent; a recomputed column would duplicate `Current Age` | Add a recomputed `age` column (initial proposal): redundant | `11_clean_users` step 3 |
| U4 | 2026-11-22 | 15 users with zip-level income $0 and 15 with yearly income < $3,000 (as low as $1), below the lower outlier fence $2,998.50 (`1_eda/02_users` §5, §8) | Set those values to empty and add an `income_suspect` flag | Values like $1 a year are almost certainly generator artefacts; empty + flag stops them distorting averages while keeping the users | (a) keep as is: distorts statistics; (b) remove the users: would cascade-remove their cards and transactions | `11_clean_users` step 4 |
| U5 | 2026-11-22 | `Person`, `Address`, `Apartment` are personal identifiers; names are not unique (7 repeats) (`1_eda/02_users` §4) | Leave them out of the cleaned users table (raw file unchanged) | Data minimisation: no fraud signal, privacy risk | Keep them: no benefit | `11_clean_users` step 5 |

## Cards

| ID | Date | EDA evidence | Decision | Why | Alternatives considered | Implemented in |
|---|---|---|---|---|---|---|
| C1 | 2026-11-22 | `Card on Dark Web` = `No` for all 6,146 cards (`1_eda/03_cards` §5) | Drop the column | A constant carries no information | – | `12_clean_cards` step 1 |
| C2 | 2026-11-22 | 90% of `Card Number` values fail the Luhn checksum; 617 `CVV` values lost leading zeros (`1_eda/03_cards` §5) | Drop both columns | Sensitive credentials with no modelling use; the card key is (User, CARD INDEX) | Keep them: privacy risk, no benefit | `12_clean_cards` step 2 |
| C3 | 2026-11-22 | `Credit Limit` is text with `$`; 31 cards have $0 (`1_eda/03_cards` §5) | Add numeric `credit_limit` and an `is_zero_credit_limit` flag | Numbers needed for features. 26 of the 31 $0 limits are on credit cards, so card type does not explain them and their meaning is unknown: flagged, not changed | Treat $0 as missing: an unverified guess | `12_clean_cards` step 3 |
| C4 | 2026-11-22 | `Expires`, `Acct Open Date` are `MM/YYYY` text; `Has Chip` is YES/NO (`1_eda/03_cards` §5) | Add `expires` (month end), `acct_open_date` (month start), `has_chip` (0/1) | Proper types for date and card-age features; month end matches how card expiry works | Month start for expiry: would mark the last month as expired | `12_clean_cards` step 4 |

## User0 file

| ID | Date | EDA evidence | Decision | Why | Alternatives considered | Implemented in |
|---|---|---|---|---|---|---|
| Z1 | 2026-11-22 | All 19,963 rows identical, in order, to the main file's rows for User 0 (`1_eda/04_user0_file` §6) | Leave the file out of the final cleaned data (re-checked against the cleaned transactions first); raw file kept for code tests | Including it would double-count User 0 and could leak the same rows into training and test | Keep it as a separate cleaned table: no use, risk of accidental merging | `13_clean_user0_file` step 1, `14_link_and_finalise` |

## Features

| ID | Date | Evidence | Decision | Why | Alternatives considered | Implemented in |
|---|---|---|---|---|---|---|
| F1 | 2026-11-28 | Train split: in-person US purchases outside the home state 0.071% fraud vs 0.023% in the home state; abroad 1.42%, online 0.82% (`3_features/20_card_behaviour` §1) | Add `outside_home_state` = 1 for in-person US purchases in a state other than the customer's home `State` | Purchases away from home are about 3× as likely to be fraud as purchases at home; online and abroad are already covered by `channel` (T4) | (a) also flag foreign purchases: repeats `channel_in_person_foreign`; (b) distance in km from home: possible in a later batch | `20_card_behaviour` step 1 |
| F2 | 2026-11-28 | Train split: 10–60 min since the card's previous transaction 0.252% fraud vs 0.059% after more than 24 h; 6–10 transactions in the previous 24 h 0.262% vs 0.059% with none (§2) | Add `secs_since_prev_tx` (empty for a card's first transaction) and `tx_count_24h` (the card's earlier transactions in the previous 24 h) | Fraud comes in quick bursts on one card; both use only earlier rows of the same card | (a) counts per calendar day: break at midnight; (b) more windows (1 h, 7 days) and spend totals: later batch | `20_card_behaviour` step 2 |
| F3 | 2026-11-28 | Train split: first visit to a merchant 1.563% fraud vs 0.060% for merchants visited before; 2.088% for cards with 1,000+ earlier transactions (§3) | Add `first_time_merchant` = 1 when the card has no earlier transaction with that `Merchant Name` | Strongest signal in this batch (12.7× the base rate): fraudsters shop where the owner never does | Merchant fraud rate (target encoding): needs careful past-only handling to avoid leakage; possible later | `20_card_behaviour` step 3 |
| F4 | 2026-11-28 | Train split: amount over 10× the card's usual 0.845% fraud, 5–10× 0.450%, vs 0.059% at 0.5–2× (§4) | Add `amount_vs_usual` = `amount` ÷ median of the card's previous 100 purchases (`amount > 0`); empty for refunds, zero amounts and cards with fewer than 10 earlier purchases | Unusually large amounts for that card are suspicious; the median ignores single large purchases, and the last 100 follow spending changes over 28 years | (a) mean of past amounts: pulled up by large purchases; (b) median of all history (the proposal's 'so far'): does not follow changes in spending | `20_card_behaviour` step 4 |

## Modelling

| ID | Date | Evidence | Decision | Why | Alternatives considered | Implemented in |
|---|---|---|---|---|---|---|
| M1 | 2026-11-29 | Validation: 0.129% fraud, so 'never fraud' is 99.87% accurate; a random score catches 0.6% of fraud at 0.5% alerts, PR-AUC 0.0013 (`4_modelling/30_baseline` §1) | Main measure: **share of fraud caught when the top 0.5% most suspicious transactions are flagged**, with precision; also PR-AUC. Measured on validation; test not loaded | Matches how a fraud team works (a fixed number of checks); accuracy says nothing at this fraud rate | (a) accuracy: meaningless here; (b) ROC-AUC: looks high even for weak models when fraud is this rare | `30_baseline` step 1 |
| M2 | 2026-11-29 | Validation: the rule flags 0.49% of transactions and catches 1,200 of 2,217 fraud rows (54.1%), precision 14.2% (§2) | Reference rule to beat: flag **first visit to the merchant and (online or abroad)** | A model is only worth its complexity if it beats a one-line rule built from the same features | Rule with amount thresholds: more tuning, same purpose | `30_baseline` step 2 |
| M3 | 2026-11-29 | Validation at 0.5% alerts: model catches 1,260 fraud rows (56.8%), precision 14.6%, vs rule 54.1%; PR-AUC 0.210 vs 0.078; at 0.1% alerts 27.6% caught with precision 35.5% (§3) | First model: `HistGradientBoostingClassifier` (default settings, early stopping) on 16 inputs (F1–F4, `channel`, `amount`, `MCC`, 7 error flags, `has_chip`); trained on all train fraud + 5% of train normal rows (seed 0). Saved to `data/models/baseline_hgb.joblib` | Gradient-boosted trees handle mixed inputs, empty values and interactions without scaling; random sampling of normal rows keeps the score order, which is all the measures use | (a) logistic regression: needs scaling and misses interactions; (b) LightGBM: an extra dependency, similar results expected | `30_baseline` step 3 |

## Open / proposed (not yet decided)

*Nothing open at the moment.*
