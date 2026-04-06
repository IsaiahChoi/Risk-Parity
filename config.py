"""
config.py
=========
Central configuration for the risk-parity-macro-regimes project.

To obtain a free FRED API key visit:
https://fred.stlouisfed.org/docs/api/api_key.html

Set the key as an environment variable before running any module:
    export FRED_API_KEY="your_key_here"

Or pass it directly to `fetch_fred_series()`.
"""

import os
from typing import Dict, List

# ---------------------------------------------------------------------------
# FRED API
# ---------------------------------------------------------------------------
# Reads from environment variable; replace the empty string with your key
# or set the env var.
FRED_API_KEY: str = os.environ.get("FRED_API_KEY", "")

# ---------------------------------------------------------------------------
# Asset universe
# ---------------------------------------------------------------------------
TICKERS: List[str] = [
    "SPY",   # US Equities
    "EFA",   # International Developed Equities
    "EEM",   # Emerging Market Equities
    "TLT",   # US Long Treasuries
    "TIP",   # US TIPS (inflation-protected)
    "GSG",   # Commodities (iShares S&P GSCI Commodity)
    "GLD",   # Gold
    "VNQ",   # US Real Estate (REIT)
]

TICKER_NAMES: Dict[str, str] = {
    "SPY": "US Equities",
    "EFA": "Intl Equities",
    "EEM": "EM Equities",
    "TLT": "Long Treasuries",
    "TIP": "TIPS",
    "GSG": "Commodities",
    "GLD": "Gold",
    "VNQ": "Real Estate",
}

# 60/40 benchmark composition (for notebook comparisons)
BENCHMARK_60_40: Dict[str, float] = {
    "SPY": 0.60,
    "TLT": 0.40,
}

# ---------------------------------------------------------------------------
# Date range
# ---------------------------------------------------------------------------
START_DATE: str = "2007-01-01"
END_DATE: str = "2024-12-31"

# ---------------------------------------------------------------------------
# FRED macro series
# ---------------------------------------------------------------------------
FRED_SERIES: Dict[str, str] = {
    "INDPRO":   "Industrial Production Index",
    "CPIAUCSL": "CPI All Urban Consumers (All Items)",
}

FRED_SERIES_IDS: List[str] = list(FRED_SERIES.keys())

# ---------------------------------------------------------------------------
# Backtest / portfolio parameters
# ---------------------------------------------------------------------------
# Rebalancing frequency for pandas resample/groupby
REBALANCE_FREQ: str = "M"  # Month-end

# Number of trading days used for trailing covariance window
LOOKBACK_COV: int = 252  # ~1 calendar year of daily data

# Months used for computing trailing medians of macro indicators
MACRO_LOOKBACK: int = 60  # 5-year rolling window

# Publication lag for macro data (months). INDPRO and CPI are typically
# released ~4 weeks after month-end; we conservatively use a 1-month lag.
MACRO_LAG: int = 1

# One-way transaction cost in basis points (applied to turnover each side)
TRANSACTION_COST_BPS: int = 5

# Annualised risk-free rate used in Sharpe / Sortino calculations
RISK_FREE_RATE: float = 0.02

# Minimum weight per asset (prevents optimizer degeneracy)
MIN_WEIGHT: float = 0.01

# ---------------------------------------------------------------------------
# EWMA covariance half-life (trading days)
# ---------------------------------------------------------------------------
EWMA_HALFLIFE: int = 63  # ~3 calendar months

# ---------------------------------------------------------------------------
# Regime labels (canonical strings used throughout the project)
# ---------------------------------------------------------------------------
REGIMES: List[str] = [
    "Goldilocks",   # High Growth + Low Inflation
    "Reflation",    # High Growth + High Inflation
    "Stagflation",  # Low Growth + High Inflation
    "Deflation",    # Low Growth + Low Inflation
]

REGIME_COLORS: Dict[str, str] = {
    "Goldilocks":  "#2ecc71",   # green
    "Reflation":   "#f39c12",   # orange
    "Stagflation": "#e74c3c",   # red
    "Deflation":   "#3498db",   # blue
}

# ---------------------------------------------------------------------------
# Default regime risk budgets for the regime-tilted strategy
# ---------------------------------------------------------------------------
# Values represent TARGET RISK CONTRIBUTION (fraction) for each asset.
# They must sum to 1.0 within each regime.
DEFAULT_REGIME_BUDGETS: Dict[str, Dict[str, float]] = {
    "Goldilocks": {
        "SPY": 0.25,
        "EFA": 0.20,
        "EEM": 0.15,
        "TLT": 0.10,
        "TIP": 0.05,
        "GSG": 0.10,
        "GLD": 0.05,
        "VNQ": 0.10,
    },
    "Reflation": {
        "SPY": 0.18,
        "EFA": 0.12,
        "EEM": 0.12,
        "TLT": 0.05,
        "TIP": 0.13,
        "GSG": 0.25,
        "GLD": 0.10,
        "VNQ": 0.05,
    },
    "Stagflation": {
        "SPY": 0.05,
        "EFA": 0.05,
        "EEM": 0.05,
        "TLT": 0.10,
        "TIP": 0.25,
        "GSG": 0.15,
        "GLD": 0.30,
        "VNQ": 0.05,
    },
    "Deflation": {
        "SPY": 0.10,
        "EFA": 0.08,
        "EEM": 0.05,
        "TLT": 0.40,
        "TIP": 0.15,
        "GSG": 0.05,
        "GLD": 0.12,
        "VNQ": 0.05,
    },
}

# Validate default budgets
for _regime, _budgets in DEFAULT_REGIME_BUDGETS.items():
    _total = sum(_budgets.values())
    assert abs(_total - 1.0) < 1e-9, (
        f"DEFAULT_REGIME_BUDGETS['{_regime}'] sums to {_total}, not 1.0"
    )
    assert set(_budgets.keys()) == set(TICKERS), (
        f"DEFAULT_REGIME_BUDGETS['{_regime}'] keys do not match TICKERS"
    )
