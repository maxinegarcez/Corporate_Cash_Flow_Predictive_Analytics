# Corporate Cash Flow & Predictive Analytics

### Corporate Treasury | FP&A | Machine Learning | Liquidity Risk

**Author:** Maxine Garcez, MBA  
**Academic Context:** MBA Data Science & Analytics — USP/ESALQ  
**Development:** Python | Spyder | Financial Data Engineering  
**Release:** December 2026

---

## Live Interactive Dashboard

[Access the Corporate Cash Flow & Predictive Analytics Dashboard](https://corporate-cash-flow-predictive-analyt.netlify.app/)

---

## 01 — Executive Overview

Traditional cash flow reporting explains where money went. Predictive treasury seeks to identify where liquidity constraints may arise, when, and why.

This project presents an end-to-end Corporate Treasury and FP&A analytical framework integrating financial accounting, bank reconciliation, direct-method cash flow, daily liquidity management, predictive modeling, and Monte Carlo liquidity stress testing.

The entire project uses synthetic financial and accounting data, including BRL and USD transactions, without relying on external macroeconomic indicators.

## 02 — Project Scope

| Indicator | Result |
|---|---:|
| Synthetic datasets | 20 |
| Total synthetic records | 254,824 |
| Companies | 3 |
| Business units | 6 |
| Bank accounts | 12 |
| Bank transactions | 26,619 |
| General ledger entries | 151,954 |
| Reconciled bank account-days | 21,912 |
| Reconciled AR/AP invoices | 23,040 |
| Cash predictor candidates | 341 |
| Monte Carlo simulations | 120,000 |
| Historical closing cash | BRL 144.93 million |
| Annual operating cash flow | BRL 17.44 million |
| Free cash flow proxy | BRL 16.05 million |

All transaction-level and daily bank reconciliation controls passed without reported exceptions.

---

## 03 — Analytical Architecture

```mermaid
flowchart TD
    A[Synthetic Financial and Accounting Data] --> B[Data Quality Validation]
    B --> C[Financial Data Engineering]
    C --> D[Bank Reconciliation]
    D --> E[Direct Cash Flow]
    E --> F[Daily Cash Position]
    F --> G[Financial KPIs]
    G --> H[Exploratory Data Analysis]
    H --> I[Feature Engineering]
    I --> J[Predictive Modeling]
    J --> K[Model Evaluation and Backtesting]
    K --> L[Monte Carlo and Liquidity Stress Testing]
    L --> M[Interactive Treasury and FP&A Dashboard]
```

---

## 04 — Methodological Framework

The financial architecture incorporates:

- Direct-method corporate cash flow.
- Accounts receivable and accounts payable.
- Payroll and tax obligations.
- Capital expenditures.
- Financial investments.
- Debt and financing activities.
- Foreign currency translation.
- Daily bank positioning and reconciliation.
- Actual versus Budget analysis.
- Financial and working capital indicators.

### Chronological Model Validation

| Data Partition | Period | Purpose |
|---|---|---|
| Training | 2021–2023 | Model estimation |
| Validation | 2024 | Model selection |
| Holdout Test | 2025 | Independent performance evaluation |
| Forward Forecast | After 31 December 2025 | Unobserved predictions |

Feature engineering and forward target construction were designed to prevent chronological data leakage.

---

## 05 — Predictive Modeling

The following algorithms were evaluated:

- Naive Baseline
- Seasonal Naive
- Ridge Regression
- Elastic Net
- Random Forest
- Histogram Gradient Boosting
- Logistic Regression

### Independent Holdout Results

| Forecast Horizon | Champion Model | MAE Reduction vs. Naive |
|---|---|---:|
| 7 Days | Elastic Net | 48.79% |
| 30 Days | Histogram Gradient Boosting | 45.43% |
| 91 Days | Random Forest | 53.91% |

These figures represent reductions in mean absolute error relative to the naive benchmark, not percentages of forecasting accuracy.

### Cash Flow Backtesting

![Cash Flow Backtesting](figures/cash_holdout_backtesting.png)

### Accounts Receivable Risk Modeling

| Metric | Holdout Result |
|---|---:|
| Champion Model | Logistic Regression |
| ROC-AUC | 0.7548 |
| Average Precision | 0.4579 |
| Brier Score | 0.1400 |

The model estimates the probability that an invoice remains unpaid 30 days after its due date.

![Accounts Receivable Model Evaluation](figures/ar_holdout_evaluation.png)

### Forecast Residual Analysis

Residual diagnostics provide additional insight into model uncertainty across the three forecast horizons.

![Forecast Residual Analysis](figures/cash_test_residuals.png)

---

## 06 — Monte Carlo Liquidity Stress Testing

The simulation framework incorporates 120,000 conditional draws across four liquidity scenarios and three forecast horizons.

### Scenario Framework

- Optimistic
- Base
- Pessimistic
- Severe

The analysis evaluates liquidity sensitivity under different financial assumptions and stress conditions.

### Monte Carlo Risk Matrix

![Monte Carlo Risk Matrix](figures/monte_carlo_risk_matrix.png)

### Liquidity Stress Scenarios

![Liquidity Stress Scenarios](figures/liquidity_stress_scenarios.png)

### Regression Stress Testing

The controlled regression stress experiment evaluates the marginal sensitivity of closing cash to reductions in customer receipts and increases in supplier payments.

The regression coefficients represent accounting sensitivities under fixed assumptions, not causal estimates.

![Regression Stress Testing](figures/regression_stress_testing.png)

### Cash Flow Sensitivity Analysis

![Cash Sensitivity Analysis](figures/cash_sensitivity_tornado.png)

### Forecast Interval Coverage

| Forecast Horizon | Nominal Coverage | Empirical Coverage |
|---|---:|---:|
| 7 Days | 90% | 82.68% |
| 30 Days | 90% | 68.36% |
| 91 Days | 90% | 47.81% |

The observed undercoverage indicates that forecast uncertainty increases across longer planning horizons and limits probabilistic interpretation of simulated liquidity outcomes.

![Forecast Interval Coverage](figures/holdout_interval_coverage.png)

---

## 07 — Financial Indicators

The analytical framework incorporates:

- Operating Cash Flow (OCF).
- Free Cash Flow (FCF) proxy.
- Cash Conversion Cycle (CCC).
- Days Sales Outstanding (DSO).
- Days Payable Outstanding (DPO).
- Days Inventory Outstanding (DIO).
- Bank Concentration.
- Minimum Operational Liquidity.
- Available Credit Facilities.
- Foreign Currency Exposure.
- Actual versus Budget Variance.
- Forecast Performance.

---

## 08 — Project Modules

| Module | Description |
|---|---|
| 00 | Environment Check |
| 01 | Synthetic Data Generation |
| 02 | Data Quality Validation |
| 03 | Financial Data Engineering |
| 04 | Bank Reconciliation |
| 05 | Direct Cash Flow |
| 06 | Daily Cash Position |
| 07 | Financial KPIs |
| 08 | Exploratory Data Analysis |
| 09 | Feature Engineering |
| 10 | Predictive Modeling |
| 11 | Model Evaluation and Backtesting |
| 12 | Monte Carlo Liquidity Stress Testing |
| 13 | Treasury and FP&A Dashboard |
| 14 | Publication Package |

---

## 09 — Repository Structure

```text
Corporate_Cash_Flow_Predictive_Analytics/
|
|-- SCRIPTS/
|-- docs/
|-- figures/
|-- results/
|-- README.md
|-- requirements.txt
|-- DEPLOYMENT.md
|-- netlify.toml
|-- source_inventory.csv
|-- publication_manifest.json
```

---

## 10 — Technologies

- Python
- Pandas
- NumPy
- SciPy
- Statsmodels
- Scikit-learn
- Matplotlib
- Seaborn
- HTML
- CSS
- JavaScript
- GitHub
- Netlify

---

## 11 — Interactive Dashboard

The interactive dashboard incorporates five analytical sections:

1. Cash Flow and Financial KPIs.
2. Daily Treasury Management.
3. Predictive Forecast and Backtesting.
4. Monte Carlo Liquidity Risk.
5. Regression Stress Testing.

[Explore the Interactive Dashboard](https://corporate-cash-flow-predictive-analyt.netlify.app/)

---

## 12 — Methodological Limitations

- All financial and accounting data are synthetic.
- Results do not represent evidence of live corporate predictive performance.
- Forecast horizons represent independent endpoints rather than a continuous cash trajectory.
- Monte Carlo outcomes are conditional on the modeled assumptions and validation residual distributions.
- Zero simulated liquidity breaches do not imply zero actual financial risk.
- Empirical interval undercoverage limits probabilistic interpretation.
- Regression stress coefficients are not causal estimates.
- Open foreign-currency AR/AP carrying values are not remeasured at period end in this prototype.
- Full raw datasets, serialized models, and private execution logs are not included in this curated repository.
- Clean-environment reproducibility has not been independently certified.
- The publication manifest records the original automated release, before subsequent README and backtesting chart enhancements.

---

## 13 — Author

**Maxine Garcez, MBA**

Corporate Finance | Treasury | FP&A | Data Science & Analytics

[LinkedIn Profile](https://www.linkedin.com/in/maxine-garcez-mba-83464337/)

---

*Transforming traditional financial reporting into predictive treasury intelligence.*
