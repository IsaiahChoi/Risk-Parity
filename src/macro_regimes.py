"""
macro_regimes.py
================
Classify monthly macro observations into a 2×2 growth/inflation regime grid.

Regime definitions
------------------
Growth indicator  : 12-month YoY change in INDPRO (Industrial Production).
Inflation indicator: 12-month YoY change in CPIAUCSL.

Each indicator is compared to its trailing ``lookback_months`` median:
  - "High" if current value ≥ trailing median, "Low" otherwise.

Four regimes
------------
+------------------+------------------+------------------+
|                  | Low Inflation    | High Inflation   |
+==================+==================+==================+
| High Growth      | Goldilocks       | Reflation        |
+------------------+------------------+------------------+
| Low Growth       | Deflation        | Stagflation      |
+------------------+------------------+------------------+
"""

from __future__ import annotations

import logging
from typing import Optional

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Canonical regime labels (must match config.REGIMES)
REGIME_LABELS = ["Goldilocks", "Reflation", "Stagflation", "Deflation"]

REGIME_COLORS = {
    "Goldilocks":  "#2ecc71",
    "Reflation":   "#f39c12",
    "Stagflation": "#e74c3c",
    "Deflation":   "#3498db",
}


# ---------------------------------------------------------------------------
# Core computations
# ---------------------------------------------------------------------------

def compute_yoy_change(series: pd.Series) -> pd.Series:
    """Compute the 12-month percent change of a monthly series.

    Args:
        series: Monthly pd.Series with a DatetimeIndex.

    Returns:
        pd.Series of 12-month percent changes; first 12 values are NaN.

    Example:
        >>> import pandas as pd
        >>> idx = pd.date_range("2000-01", periods=24, freq="ME")
        >>> s = pd.Series(range(1, 25), index=idx, dtype=float)
        >>> yoy = compute_yoy_change(s)
        >>> len(yoy.dropna())
        12
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        series = series.copy()
        series.index = pd.DatetimeIndex(series.index)

    yoy = series.pct_change(periods=12) * 100.0
    yoy.name = f"{series.name}_YoY" if series.name else "YoY"
    return yoy


def classify_regime(
    indpro_yoy: pd.Series,
    cpi_yoy: pd.Series,
    lookback_months: int = 60,
) -> pd.Series:
    """Classify each month into one of four macro regimes.

    At each date ``t`` the trailing median is computed over the window
    ``[t - lookback_months + 1, t]`` (inclusive) to avoid look-ahead bias.
    The classification is therefore fully backward-looking.

    Args:
        indpro_yoy: Monthly series of INDPRO YoY percent changes.
        cpi_yoy: Monthly series of CPI YoY percent changes.
        lookback_months: Number of past months used for median computation
            (default 60 = 5 years).

    Returns:
        pd.Series of regime labels aligned to the input index.
        Months with insufficient history (< lookback_months) are NaN.

    Raises:
        ValueError: If the two series have different lengths or indices.
    """
    if not indpro_yoy.index.equals(cpi_yoy.index):
        # Align on common index
        indpro_yoy, cpi_yoy = indpro_yoy.align(cpi_yoy, join="inner")
        logger.warning(
            "indpro_yoy and cpi_yoy had different indices; aligned to %d "
            "common dates.",
            len(indpro_yoy),
        )

    regimes: list[Optional[str]] = []

    for i in range(len(indpro_yoy)):
        # Need at least lookback_months observations (including current)
        if i < lookback_months - 1:
            regimes.append(None)
            continue

        window_growth = indpro_yoy.iloc[i - lookback_months + 1 : i + 1]
        window_infl = cpi_yoy.iloc[i - lookback_months + 1 : i + 1]

        # Drop NaNs inside the window
        valid_growth = window_growth.dropna()
        valid_infl = window_infl.dropna()

        if valid_growth.empty or valid_infl.empty:
            regimes.append(None)
            continue

        med_growth = float(np.median(valid_growth.values))
        med_infl = float(np.median(valid_infl.values))

        current_growth = indpro_yoy.iloc[i]
        current_infl = cpi_yoy.iloc[i]

        if pd.isna(current_growth) or pd.isna(current_infl):
            regimes.append(None)
            continue

        high_growth = current_growth >= med_growth
        high_infl = current_infl >= med_infl

        if high_growth and not high_infl:
            regimes.append("Goldilocks")
        elif high_growth and high_infl:
            regimes.append("Reflation")
        elif not high_growth and high_infl:
            regimes.append("Stagflation")
        else:
            regimes.append("Deflation")

    regime_series = pd.Series(
        regimes,
        index=indpro_yoy.index,
        name="regime",
        dtype=object,
    )
    return regime_series


def add_regime_lag(regime_series: pd.Series, lag_months: int = 1) -> pd.Series:
    """Shift regime labels forward to prevent look-ahead bias.

    Macro data released at end of month T refers to economic conditions in
    month T-1. By shifting forward by ``lag_months`` the regime known at
    end of month T is applied to the *next* month's allocation.

    Args:
        regime_series: Monthly series of regime labels.
        lag_months: Number of months to shift forward (default 1).

    Returns:
        Lagged pd.Series with the same index (first ``lag_months`` values
        will be NaN).
    """
    lagged = regime_series.shift(lag_months)
    lagged.name = f"{regime_series.name}_lag{lag_months}"
    return lagged


def regime_summary(regime_series: pd.Series) -> pd.DataFrame:
    """Summarise the frequency of each regime.

    Args:
        regime_series: Monthly series of regime labels (may contain NaN).

    Returns:
        DataFrame with columns ["Regime", "Months", "Fraction (%)"] sorted
        by the canonical regime order.
    """
    clean = regime_series.dropna()
    counts = clean.value_counts()

    rows = []
    for label in REGIME_LABELS:
        n = int(counts.get(label, 0))
        frac = 100.0 * n / len(clean) if len(clean) > 0 else 0.0
        rows.append({"Regime": label, "Months": n, "Fraction (%)": round(frac, 1)})

    df = pd.DataFrame(rows)
    return df


# ---------------------------------------------------------------------------
# Conditional asset performance
# ---------------------------------------------------------------------------

def average_returns_by_regime(
    monthly_returns: pd.DataFrame,
    regime_series: pd.Series,
) -> pd.DataFrame:
    """Compute mean monthly return per asset per regime.

    Args:
        monthly_returns: DataFrame of monthly simple returns (columns = tickers).
        regime_series: Monthly regime labels (aligned to monthly_returns index).

    Returns:
        DataFrame with regimes as rows and tickers as columns.
        Values are annualised average returns (%).
    """
    combined = monthly_returns.copy()
    combined["regime"] = regime_series

    result = (
        combined.groupby("regime")
        .mean()
        .drop(columns=["regime"], errors="ignore")
        .mul(12 * 100)  # annualise and convert to %
        .reindex(REGIME_LABELS)
    )
    return result


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_regime_timeline(
    regime_series: pd.Series,
    ax: Optional[plt.Axes] = None,
    title: str = "Macro Regime Timeline",
    figsize: tuple = (14, 2.5),
) -> plt.Figure:
    """Draw a horizontal span chart coloured by regime.

    Each contiguous block of the same regime is shaded with the canonical
    colour (green=Goldilocks, orange=Reflation, red=Stagflation, blue=Deflation).

    Args:
        regime_series: Monthly series of regime labels.
        ax: Optional existing Axes to draw on. A new figure is created if None.
        title: Plot title.
        figsize: Figure size (width, height) in inches.

    Returns:
        The matplotlib Figure object.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.get_figure()

    clean = regime_series.dropna()
    if clean.empty:
        ax.set_title(title)
        return fig  # type: ignore[return-value]

    dates = clean.index.to_list()
    labels = clean.values.tolist()

    # Identify contiguous blocks
    blocks: list[tuple] = []  # (start_date, end_date, label)
    block_start = dates[0]
    current_label = labels[0]

    for date, label in zip(dates[1:], labels[1:]):
        if label != current_label:
            blocks.append((block_start, date, current_label))
            block_start = date
            current_label = label
    blocks.append((block_start, dates[-1], current_label))

    for start, end, label in blocks:
        color = REGIME_COLORS.get(label, "#cccccc")
        ax.axvspan(start, end, alpha=0.6, color=color, linewidth=0)

    # Legend
    patches = [
        mpatches.Patch(color=REGIME_COLORS[r], label=r, alpha=0.7)
        for r in REGIME_LABELS
    ]
    ax.legend(handles=patches, loc="upper left", fontsize=8, ncol=4)
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlim(dates[0], dates[-1])

    fig.tight_layout()
    return fig  # type: ignore[return-value]


def plot_macro_indicators(
    indpro_yoy: pd.Series,
    cpi_yoy: pd.Series,
    regime_series: pd.Series,
    lookback_months: int = 60,
    figsize: tuple = (14, 6),
) -> plt.Figure:
    """Plot INDPRO YoY and CPI YoY with their trailing medians and regimes.

    Args:
        indpro_yoy: INDPRO 12-month percent change series.
        cpi_yoy: CPI 12-month percent change series.
        regime_series: Monthly regime labels.
        lookback_months: Window size for trailing median (for annotation).
        figsize: Figure size.

    Returns:
        The matplotlib Figure object.
    """
    fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)

    # --- Panel 1: INDPRO YoY ---
    ax1 = axes[0]
    ax1.plot(indpro_yoy.index, indpro_yoy.values, color="#2c3e50", linewidth=1.2,
             label="INDPRO YoY (%)")
    rolling_med_growth = indpro_yoy.rolling(lookback_months, min_periods=lookback_months).median()
    ax1.plot(rolling_med_growth.index, rolling_med_growth.values,
             "--", color="#e74c3c", linewidth=1, label=f"{lookback_months}m Median")
    ax1.axhline(0, color="grey", linewidth=0.5)
    ax1.set_ylabel("INDPRO YoY (%)", fontsize=9)
    ax1.legend(fontsize=8)
    ax1.set_title("Industrial Production – 12-Month Change", fontsize=10)

    # --- Panel 2: CPI YoY ---
    ax2 = axes[1]
    ax2.plot(cpi_yoy.index, cpi_yoy.values, color="#2c3e50", linewidth=1.2,
             label="CPI YoY (%)")
    rolling_med_infl = cpi_yoy.rolling(lookback_months, min_periods=lookback_months).median()
    ax2.plot(rolling_med_infl.index, rolling_med_infl.values,
             "--", color="#e74c3c", linewidth=1, label=f"{lookback_months}m Median")
    ax2.axhline(0, color="grey", linewidth=0.5)
    ax2.set_ylabel("CPI YoY (%)", fontsize=9)
    ax2.legend(fontsize=8)
    ax2.set_title("CPI All Urban – 12-Month Change", fontsize=10)

    # --- Panel 3: Regime timeline ---
    plot_regime_timeline(regime_series, ax=axes[2], title="Macro Regime")

    fig.tight_layout()
    return fig  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Full pipeline helper
# ---------------------------------------------------------------------------

def build_regimes(
    macro_df: pd.DataFrame,
    lookback_months: int = 60,
    lag_months: int = 1,
) -> dict:
    """End-to-end regime construction from raw FRED data.

    Args:
        macro_df: DataFrame with columns "INDPRO" and "CPIAUCSL" at
            monthly frequency.
        lookback_months: Trailing window for median computation.
        lag_months: Publication lag to apply.

    Returns:
        Dict with keys:
            "indpro_yoy"      : pd.Series
            "cpi_yoy"         : pd.Series
            "regime_raw"      : pd.Series (no lag)
            "regime_lagged"   : pd.Series (with lag applied)
            "regime_summary"  : pd.DataFrame
    """
    indpro_yoy = compute_yoy_change(macro_df["INDPRO"])
    cpi_yoy = compute_yoy_change(macro_df["CPIAUCSL"])

    # Align both series to the same index before classification
    indpro_aligned, cpi_aligned = indpro_yoy.align(cpi_yoy, join="inner")

    regime_raw = classify_regime(indpro_aligned, cpi_aligned, lookback_months)
    regime_lagged = add_regime_lag(regime_raw, lag_months)

    return {
        "indpro_yoy": indpro_yoy,
        "cpi_yoy": cpi_yoy,
        "regime_raw": regime_raw,
        "regime_lagged": regime_lagged,
        "regime_summary": regime_summary(regime_lagged),
    }
