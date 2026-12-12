# Model card: card-transaction fraud score

A one-page summary of what the model is, what it is for, how well it works and where it stops working. Details
and evidence: [DECISIONS.md](DECISIONS.md) (decision IDs in brackets) and the notebooks in [`4_modelling/`](4_modelling).

## Model

| | |
|---|---|
| **Output** | A risk score per card transaction (log-odds). Higher = more likely fraud. Transactions are ranked by score and the top share is sent for review |
| **Type** | Average of 3 XGBoost models (gradient-boosted trees: depth 6, 800 trees, learning rate 0.1, L2 penalty 1), each trained on all fraud rows plus a random 20% of normal rows (seeds 3–5) [M6–M8, M10] |
| **Inputs** | 25, all known at the time of the transaction: amount, channel (online / in person US / abroad), shop type (MCC), 7 error flags, card has chip, and 13 behaviour features built only from the card's **earlier** transactions (first visit to merchant or shop type, amount and 24-hour spend vs the card's usual, distance from home, time since previous transaction, unusual hour for the card, recent errors) [F1–F10, M9] |
| **Trained on** | Transactions up to 31 Oct 2018 (train + validation) [M11] |
| **Files** | `data/models/final_xgb_avg3.joblib`; a copy for the demo in `demo/model/` |
| **Version / date** | Final model of this project, Dec 2026 |

## Intended use

- **Ranking transactions for human review** by a fraud team with a fixed review capacity.
- Recommended alert level: about **0.16%** of transactions at a review cost of $5 (chosen by total cost on the most
  recent labelled year) [M20]; 0.5% is the standard used to compare models [M1].
- Each alert comes with an explanation of the inputs that pushed the score (TreeSHAP) [M18].

**Not intended for:** declining transactions or blocking cards without a human decision; credit, pricing or any
decision about a customer other than fraud review; real customers without retraining and validation on real data.

## Data

IBM's synthetic TabFormer credit-card data: 24.4M transactions of 2,000 synthetic customers, 1991–2019, 0.12% fraud
(Altman, *Synthesizing Credit Card Transactions*, arXiv:1910.03033). Split by time: train to Oct 2017, validation
Nov 2017 – Oct 2018, test Nov 2018 – Oct 2019 [P5]. No real people. Names, card numbers and CVVs dropped during
cleaning; no protected characteristics (gender, age) used as inputs [F11].

## Performance

| Evaluation | Fraud caught at 0.5% alerts | Other |
|---|---|---|
| **Test year** (Nov 2018 – Oct 2019, used once) | **92.5%** (2,419 of 2,616) | PR-AUC 0.78; 86.5% of alerts are fraud at 0.1% alerts [M11] |
| **Walk-forward**, 12 one-year windows 2008–2019 | median **92.0%**, pooled 86.5%, lowest 72.4% | 95% ranges ±1–4 points (card-level bootstrap) [M14] |
| Same model trained to Oct 2017, on the test year | 76.3% | expected level for a fraud type new to the model [M11] |
| In money, test year | 94.9% of fraud dollars caught; 98.5% stopped if cards are blocked at the first caught fraud | cost-based level: $23k total cost vs $46k at 0.5% [M19, M20] |

Compared with logistic regression, random forest, a neural network, LightGBM and Isolation Forest on the same
walk-forward windows, XGBoost caught the most fraud in all 12 years [M16, M17].

## Limitations and risks

- **Synthetic data.** Patterns (for example the abrupt switch of fraud to "in person abroad" in Nov 2017) come from a
  generator. The method transfers; the numbers do not.
- **Fraud changes.** Performance drops to about 72–76% in a year when fraud changes type [M11, M14]. The model leans
  on shop type, distance from home (empty = online or abroad), channel and time of day [M18]: transactions abroad
  carry a higher score, so legitimate travellers get more false alarms.
- **Inputs that change meaning were left out.** Chip use and card age raised fraud scores before 2017 and misled
  the model afterwards [M12].
- **Labels.** Results assume fraud labels are complete and arrive within about a month. Unreported fraud or slow
  chargebacks would weaken both the evaluation and the monthly retraining.
- **Not measured:** customer inconvenience from false alarms or blocked cards; fairness across customer groups (no
  protected characteristics are available or used as inputs, but income or location could act as proxies).

## Monitoring and maintenance

- **Retrain monthly** on all labelled history: after the 2017 switch, monthly retraining caught 90.5% of fraud vs
  75.3% for a model left unchanged [M24].
- **Monthly checks** [M23]: fraud mix (channel of labelled fraud vs the previous 12 months, alarm at PSI above 1.0);
  share of alerts by channel as an early hint before labels arrive; fraud caught once labels arrive. Input drift on
  all transactions is *not* a useful alarm here (largest PSI 0.008 in 142 months).
- **Review capacity:** plan a steady base for false alarms (about 2 a day at 0.16%) plus a buffer of about 2× the
  average for fraud waves; fraud volume itself cannot be forecast [M21, M22].

## Explanations

Every score can be split into one contribution per input plus a baseline that add up exactly to the score
(XGBoost TreeSHAP). Computed on the CPU: on the GPU the contributions did not add up for this model [M18]. Try it in
the [demo](demo/app.py).
