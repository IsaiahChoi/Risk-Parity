# risk-parity-macro-regimes

A Python research framework that builds **risk-parity** and **risk-budgeting** portfolios across a multi-asset ETF universe and overlays a **macro regime classification** (Bridgewater-style growth/inflation quadrants) to study conditional performance.

---

## Motivation

Bridgewater's *All Weather* framework argues that a truly balanced portfolio should hold assets that perform well in each of four macro environments defined by the relationship between economic growth and inflation relative to expectations. This project operationalises that insight by:

1. **Classifying the macro regime** each month using publicly available FRED data (INDPRO for growth, CPI for inflation) against 5-year trailing medians.
2. **Constructing risk-parity portfolios** using Equal Risk Contribution (ERC), where each asset contributes the same fraction of total portfolio risk rather than the same dollar amount.
3. **Tilting the risk budget** toward assets empirically or theoretically expected to outperform in the current regime (e.g., more gold/TIPS in Stagflation, more equities in Goldilocks).
4. **Back-testing** the strategies from 2007–2024 with realistic transaction costs and strict no-look-ahead constraints.

---

## Regime Framework

The 2×2 macro regime grid:

```
                   LOW INFLATION          HIGH INFLATION
                ┌─────────────────────┬─────────────────────┐
  HIGH GROWTH   │    GOLDILOCKS        │    REFLATION         │
                │  Equities, RE, IG   │  Commodities, TIPS  │
                │                     │  EM Equities         │
                ├─────────────────────┼─────────────────────┤
  LOW GROWTH    │    DEFLATION         │    STAGFLATION       │
                │  Long Treasuries    │  Gold, TIPS         │
                │  Gold               │  Reduce equities    │
                └─────────────────────┴─────────────────────┘

Growth indicator  : 12-month YoY change in INDPRO (FRED: INDPRO)
                    "High" if ≥ trailing 60-month median
Inflation indicator: 12-month YoY change in CPI (FRED: CPIAUCSL)
                    "High" if ≥ trailing 60-month median
Publication lag   : 1 month (regime known at end of month T is applied
                    to month T+1 allocation)
```

---

## Asset Universe

| Ticker | Asset Class |
|--------|-------------|
| SPY    | US Equities (S&P 500) |
| EFA    | International Developed Equities |
| EEM    | Emerging Market Equities |
| TLT    | US Long Treasuries (20+ yr) |
| TIP    | US TIPS (inflation-linked) |
| GSG    | Commodities (S&P GSCI) |
| GLD    | Gold |
| VNQ    | US Real Estate (REITs) |

**Period:** 2007-01-01 to 2024-12-31

---

## Project Structure

```
risk-parity-macro-regimes/
├── README.md
├── requirements.txt
├── config.py                   ← All parameters, tickers, FRED series IDs
├── src/
│   ├── __init__.py
│   ├── data_loader.py          ← yfinance + fredapi data fetching
│   ├── macro_regimes.py        ← YoY computation, regime classification, plots
│   ├── risk_parity.py          ← ERC, risk-budget, inverse-vol optimisers
│   ├── backtester.py           ← Regime-aware back-testing engine
│   ├── analytics.py            ← Performance metrics, drawdowns, visualisations
│   └── utils.py                ← Logging, date helpers, plot styling
├── notebooks/
│   └── regime_aware_risk_parity.ipynb   ← Full end-to-end analysis notebook
└── tests/
    ├── test_regimes.py         ← Unit tests for macro regime logic
    └── test_risk_parity.py     ← Unit tests for portfolio optimisers
```

---

## Quick Start

### 1. Prerequisites

- Python 3.10+
- A free FRED API key: https://fred.stlouisfed.org/docs/api/api_key.html

### 2. Install

```bash
git clone https://github.com/your-username/risk-parity-macro-regimes.git
cd risk-parity-macro-regimes
pip install -r requirements.txt
```

### 3. Set FRED API key

```bash
export FRED_API_KEY="your_key_here"
```

Or edit `config.py` directly:
```python
FRED_API_KEY: str = "your_key_here"
```

### 4. Run the notebook

```bash
cd notebooks
jupyter notebook regime_aware_risk_parity.ipynb
```

### 5. Run tests

```bash
pytest tests/ -v
```

---

## Module Summaries

### `config.py`
Central configuration: tickers, date range, FRED series IDs, portfolio parameters (rebalancing frequency, covariance lookback, macro lookback, transaction costs, minimum weights, regime definitions, default risk budgets).

### `src/data_loader.py`
- `fetch_prices(tickers, start, end)` → daily adjusted-close prices via yfinance.
- `fetch_fred_series(series_ids, start, end, api_key)` → monthly FRED data via fredapi.
- `load_all_data(...)` → convenience loader returning daily prices, monthly prices, daily returns, monthly returns, and macro data in one call.

### `src/macro_regimes.py`
- `compute_yoy_change(series)` → 12-month percent change.
- `classify_regime(indpro_yoy, cpi_yoy, lookback_months)` → pd.Series of regime labels.
- `add_regime_lag(regime_series, lag_months)` → shift labels to prevent look-ahead.
- `regime_summary(regime_series)` → frequency table.
- `build_regimes(macro_df, ...)` → end-to-end convenience pipeline.
- Plotting functions: `plot_regime_timeline`, `plot_macro_indicators`.

### `src/risk_parity.py`
- Covariance estimators: `sample_covariance`, `ewma_covariance`, `ledoit_wolf_covariance`.
- Portfolio constructors: `equal_risk_contribution`, `risk_budget_allocation`, `inverse_volatility`, `equal_weight`.
- Risk analysis: `compute_risk_contributions`.

### `src/backtester.py`
`RegimeAwareBacktester` class with methods:
- `run_static_risk_parity()` — monthly ERC, no regime signal.
- `run_regime_tilted(regime_budgets)` — risk-budget allocation tilted by current regime.
- `run_inverse_vol()` — 1/σ baseline.
- `run_equal_weight()` — 1/n baseline.
- `run_sixty_forty()` — 60% SPY / 40% TLT benchmark.
- `run_all(regime_budgets)` — run all strategies in one call.

### `src/analytics.py`
- `performance_summary(returns, rf)` → annualised return, vol, Sharpe, Sortino, max drawdown, Calmar, skew, kurtosis, VaR, CVaR.
- `conditional_performance(returns, regime_series)` → metrics split by regime.
- `comparison_table(results_dict)` → multi-strategy comparison DataFrame.
- `regime_transition_analysis(...)` → performance after regime shifts.
- `rolling_risk_contributions(weights_history, prices)` → time-varying risk contributions.
- Plotting: `plot_cumulative_returns`, `plot_drawdowns`, `plot_weights_history`, `plot_risk_contributions`, `plot_correlation_matrix`, `plot_regime_sharpe_bars`.

### `src/utils.py`
Logging setup, matplotlib style, date utilities, weight validation, format helpers.

---

## Key Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `REBALANCE_FREQ` | `"M"` | Monthly rebalancing |
| `LOOKBACK_COV` | `252` | Days of daily returns for covariance estimation |
| `MACRO_LOOKBACK` | `60` | Months for trailing median computation |
| `MACRO_LAG` | `1` | Publication lag in months |
| `TRANSACTION_COST_BPS` | `5` | One-way cost in basis points |
| `MIN_WEIGHT` | `0.01` | Minimum weight per asset (prevents degeneracy) |
| `EWMA_HALFLIFE` | `63` | EWMA half-life in trading days (~3 months) |

---

## Default Regime Risk Budgets

| Asset | Goldilocks | Reflation | Stagflation | Deflation |
|-------|-----------|-----------|-------------|-----------|
| SPY   | 25% | 18% | 5%  | 10% |
| EFA   | 20% | 12% | 5%  | 8%  |
| EEM   | 15% | 12% | 5%  | 5%  |
| TLT   | 10% | 5%  | 10% | 40% |
| TIP   | 5%  | 13% | 25% | 15% |
| GSG   | 10% | 25% | 15% | 5%  |
| GLD   | 5%  | 10% | 30% | 12% |
| VNQ   | 10% | 5%  | 5%  | 5%  |

Budgets represent **target risk contributions** (not dollar weights) and sum to 100% within each regime.

---

## No Look-Ahead Guarantee

The framework enforces strict no-look-ahead at two levels:

1. **Macro regimes**: Classification at month T uses only data from months ≤ T-1 (controlled by `MACRO_LAG`). The `add_regime_lag()` function shifts the regime series forward before it is passed to the backtester.
2. **Covariance estimation**: The trailing window used for covariance contains only historical returns up to and including the rebalance date. Future prices are never accessed.

---

## References

- Bridgewater Associates (2011). *The All Weather Story*. Available at bridgewater.com.
- Qian, E. (2005). *Risk Parity Portfolios: Efficient Portfolios Through True Diversification*. PanAgora Asset Management White Paper.
- Qian, E. (2016). *Risk Parity Fundamentals*. CRC Press.
- Roncalli, T. (2013). *Introduction to Risk Parity and Budgeting*. CRC Press.
- Ledoit, O. & Wolf, M. (2004). Honey, I Shrunk the Sample Covariance Matrix. *Journal of Portfolio Management*, 30(4), 110–119.

---

## License

MIT License. Copyright © 2024. See LICENSE file for full text.

```
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
```
