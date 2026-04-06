"""
utils.py
========
Shared utilities: logging setup, date helpers, matplotlib styling, and
miscellaneous functions used across multiple modules.
"""

from __future__ import annotations

import logging
import sys
from typing import List, Optional, Tuple

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def setup_logging(
    level: int = logging.INFO,
    fmt: str = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
) -> None:
    """Configure the root logger to output to stdout.

    Args:
        level: Logging level (default logging.INFO).
        fmt: Log format string.
    """
    logging.basicConfig(
        level=level,
        format=fmt,
        stream=sys.stdout,
        force=True,  # Override any existing handlers
    )


# ---------------------------------------------------------------------------
# Matplotlib style
# ---------------------------------------------------------------------------

def set_plot_style() -> None:
    """Apply a clean, publication-quality matplotlib style."""
    mpl.rcParams.update(
        {
            "figure.dpi": 120,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "lines.linewidth": 1.5,
            "figure.figsize": (12, 5),
        }
    )


# ---------------------------------------------------------------------------
# Date utilities
# ---------------------------------------------------------------------------

def to_month_end(date: pd.Timestamp) -> pd.Timestamp:
    """Return the month-end date for the given timestamp.

    Args:
        date: Input timestamp.

    Returns:
        Month-end Timestamp.
    """
    return date + pd.offsets.MonthEnd(0)


def date_range_months(start: str, end: str) -> pd.DatetimeIndex:
    """Generate a month-end DatetimeIndex between start and end.

    Args:
        start: Start date string ("YYYY-MM-DD").
        end: End date string ("YYYY-MM-DD").

    Returns:
        Month-end DatetimeIndex.
    """
    return pd.date_range(start=start, end=end, freq="ME")


def parse_date(date_str: str) -> pd.Timestamp:
    """Parse a date string into a pandas Timestamp.

    Args:
        date_str: Date string in any pandas-parseable format.

    Returns:
        pd.Timestamp.
    """
    return pd.Timestamp(date_str)


# ---------------------------------------------------------------------------
# Financial utilities
# ---------------------------------------------------------------------------

def annualise_return(total_return: float, n_years: float) -> float:
    """Convert a total return to an annualised geometric return.

    Args:
        total_return: Total cumulative return (e.g. 0.5 for 50%).
        n_years: Number of years.

    Returns:
        Annualised return (e.g. 0.084 for 8.4% p.a.).

    Raises:
        ValueError: If n_years is 0.
    """
    if n_years == 0:
        raise ValueError("n_years must be non-zero.")
    return (1 + total_return) ** (1 / n_years) - 1


def rolling_sharpe(
    returns: pd.Series,
    window: int = 252,
    rf_daily: float = 0.02 / 252,
) -> pd.Series:
    """Compute rolling annualised Sharpe ratio.

    Args:
        returns: Daily return series.
        window: Rolling window in trading days (default 252).
        rf_daily: Daily risk-free rate.

    Returns:
        Rolling Sharpe ratio series.
    """
    excess = returns - rf_daily
    roll_mean = excess.rolling(window).mean()
    roll_std = returns.rolling(window).std()
    sharpe = roll_mean / roll_std * np.sqrt(window)
    sharpe.name = "rolling_sharpe"
    return sharpe


def compute_turnover_stats(turnover: pd.Series) -> dict:
    """Summarise turnover statistics.

    Args:
        turnover: Series of one-way turnover values per rebalance.

    Returns:
        Dict with mean, median, max turnover (annualised assuming monthly).
    """
    ann_factor = 12  # Monthly rebalancing → 12× per year
    return {
        "mean_annual_turnover": float(turnover.mean() * ann_factor * 100),
        "median_annual_turnover": float(turnover.median() * ann_factor * 100),
        "max_single_turnover": float(turnover.max() * 100),
    }


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------

def format_pct(df: pd.DataFrame, decimals: int = 2) -> pd.DataFrame:
    """Format all numeric columns of a DataFrame as percentage strings.

    Args:
        df: Input DataFrame.
        decimals: Decimal places.

    Returns:
        DataFrame with formatted string values.
    """
    return df.applymap(
        lambda x: f"{x:.{decimals}f}%" if isinstance(x, (int, float)) and not np.isnan(x) else x
    )


def reindex_to_daily(
    monthly_series: pd.Series,
    daily_index: pd.DatetimeIndex,
    method: str = "ffill",
) -> pd.Series:
    """Expand a monthly series to a daily DatetimeIndex by forward-filling.

    Args:
        monthly_series: Monthly pd.Series.
        daily_index: Target daily DatetimeIndex.
        method: Fill method passed to pd.Series.reindex (default "ffill").

    Returns:
        Daily pd.Series.
    """
    return monthly_series.reindex(daily_index, method=method)


def pct_to_decimal(series: pd.Series) -> pd.Series:
    """Convert percentage values to decimals (divide by 100).

    Args:
        series: pd.Series of percentage values.

    Returns:
        pd.Series with values divided by 100.
    """
    return series / 100.0


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def validate_weights(weights: pd.Series, tol: float = 1e-4) -> bool:
    """Check that weights are non-negative and sum to 1.

    Args:
        weights: Weight series.
        tol: Tolerance for sum check.

    Returns:
        True if valid, raises AssertionError otherwise.

    Raises:
        AssertionError: If weights are invalid.
    """
    assert (weights >= 0).all(), "Negative weights detected."
    assert abs(weights.sum() - 1.0) < tol, (
        f"Weights sum to {weights.sum():.6f}, expected 1.0 ± {tol}."
    )
    return True


def validate_risk_contributions(rc: pd.Series, tol: float = 1e-4) -> bool:
    """Check that risk contributions sum to 1.

    Args:
        rc: Risk contribution series.
        tol: Tolerance.

    Returns:
        True if valid.

    Raises:
        AssertionError: If contributions are invalid.
    """
    assert (rc >= -tol).all(), "Negative risk contributions detected."
    assert abs(rc.sum() - 1.0) < tol, (
        f"Risk contributions sum to {rc.sum():.6f}, expected 1.0 ± {tol}."
    )
    return True


# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------

def print_section(title: str, width: int = 70) -> None:
    """Print a formatted section header to stdout.

    Args:
        title: Section title.
        width: Total width of the separator line.
    """
    sep = "=" * width
    print(f"\n{sep}")
    print(f"  {title}")
    print(sep)


def print_summary(metrics: dict, name: str = "Strategy") -> None:
    """Pretty-print a performance metrics dict.

    Args:
        metrics: Dict from ``analytics.performance_summary()``.
        name: Strategy label.
    """
    print_section(f"Performance Summary — {name}")
    for key, val in metrics.items():
        if isinstance(val, float):
            print(f"  {key:<22}: {val:>10.4f}")
        else:
            print(f"  {key:<22}: {val:>10}")
