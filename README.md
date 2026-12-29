# Corporate Cash Flow & Predictive Analytics

**Author:** Maxine Garcez, MBA | MBA Data Science & Analytics — USP/ESALQ

Live deployment pending; open docs/index.html locally.

An end-to-end treasury and FP&A research prototype using entirely synthetic
corporate accounting and financial data in BRL/USD, without macroeconomic inputs.

## Architecture
Synthetic ERP and bank data → quality validation → financial engineering →
bank reconciliation → direct cash flow → daily cash position → financial KPIs →
EDA → feature engineering → predictive modeling → chronological holdout →
Monte Carlo liquidity stress testing → interactive dashboard → publication.

## Results (synthetic)
Historical window: 2021-01-01 to 2025-12-31.
Consolidated closing cash: R$ 144.93 million.
Annual operating cash flow: R$ 17.44 million.
Cash forecast performance: untouched 2025 holdout, reduction in MAE relative
to the naive baseline (not an accuracy percentage).

| Horizon | Champion | MAE reduction | Empirical interval coverage |
|---|---|---:|---:|
| 7 days | ELASTIC_NET | 48.79% | 82.68% |
| 30 days | HIST_GRADIENT_BOOSTING | 45.43% | 68.36% |
| 91 days | RANDOM_FOREST | 53.91% | 47.81% |

AR risk champion: LOGISTIC; holdout ROC-AUC 0.7548,
average precision 0.4579, Brier score 0.1400.

Monte Carlo: 120,000 conditional endpoint draws across the scenario/horizon grid.
Severe 91-day closing cash P05: R$ 103.28 million;
origin liquidity floor: R$ 5.82 million.

## Limitations
- Synthetic results are not evidence of real-world financial performance.
- Forecast horizons are independent endpoints, not a continuous cash path.
- Scenario stresses are assumptions, not predicted event probabilities.
- Empirical coverage is below nominal where indicated; simulated probabilities
  are not calibrated guarantees and are not intraperiod breach probabilities.
- Regression stress experiment is an accounting sensitivity, not causal inference.
- AR discrimination is distinct from cash forecasting accuracy.

## Repository contents
- docs/index.html: standalone offline dashboard (includes synthetic data).
- results/: curated model and liquidity summary tables.
- figures/: seven audited stress-testing visualizations.
- SCRIPTS/: 15/15 source modules exported with portable root where possible.
- source_inventory.csv: omitted/ambiguous files require manual review.
- requirements.txt: selected installed dependency versions, not a full lockfile.

See DEPLOYMENT.md for local and public hosting instructions. Raw data, model
binaries, logs and machine-specific configuration are not included. The source
snapshot is for review; clean-environment reproducibility is not yet certified.
