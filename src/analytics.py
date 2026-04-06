"""
analytics.py
============
Performance measurement, attribution, and visualisation utilities.

All return inputs are expected as pd.Series or pd.DataFrame of daily
simple (arithmetic) returns unless otherwise noted.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Union

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Canonical regime labels (mirrors macro_regimes.py)
REGIME_LABELS = ["Goldilocks", "Reflation", "Stagflation", "Deflation"]

REGIME_COLORS = {
    "Goldilocks":  "#2ecc71",
    "Reflation":   "#f39c12",
    "Stagflation": "#e74c3c",
    "Deflation":   "#3498db",
}

TRADING_DAYS_PER_YEAR = 252


# ---------------------------------------------------------------------------
# Core performance metrics
# ---------------------------------------------------------------------------

def performance_summary(
    returns: pd.Series,
    rf: float = 0.02,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> Dict[str, float]:
    """Compute a comprehensive set of risk-return metrics.

    Args:
        returns: Daily simple return series.
        rf: Annualised risk-free rate (default 2%).
        trading_days: Number of trading days per year (default 252).

    Returns:
        Dict with keys:
            "ann_return"   : Annualised geometric return (%).
            "ann_vol"      : Annualised volatility (%).
            "sharpe"       : Annualised Sharpe ratio.
            "sortino"      : Annualised Sortino ratio.
            "max_dd"       : Maximum drawdown (%).
            "calmar"       : Calmar ratio (ann_return / |max_dd|).
            "skew"         : Return skewness.
            "kurtosis"     : Excess kurtosis.
            "var_5pct"     : 5% Historical VaR (%).
            "cvar_5pct"    : 5% CVaR / Expected Shortfall (%).
            "n_days"       : Number of observations.
    """
    clean = returns.dropna()
    n = len(clean)

    if n == 0:
        return {k: np.nan for k in [
            "ann_return", "ann_vol", "sharpe", "sortino", "max_dd",
            "calmar", "skew", "kurtosis", "var_5pct", "cvar_5pct", "n_days",
        ]}

    # Annualised geometric return
    total_ret = (1 + clean).prod()
    n_years = n / trading_days
    ann_ret = (total_ret ** (1 / n_years) - 1) * 100  # percent

    # Annualised volatility
    ann_vol = float(clean.std() * np.sqrt(trading_days) * 100)

    # Daily risk-free rate
    rf_daily = (1 + rf) ** (1 / trading_days) - 1

    # Sharpe
    excess = clean - rf_daily
    sharpe = float(excess.mean() / clean.std() * np.sqrt(trading_days)) if clean.std() > 0 else np.nan

    # Sortino (downside deviation using rf as MAR)
    downside = clean[clean < rf_daily] - rf_daily
    downside_std = np.sqrt((downside ** 2).mean()) if len(downside) > 0 else np.nan
    if downside_std and downside_std > 0:
        sortino = float(excess.mean() / downside_std * np.sqrt(trading_days))
    else:
        sortino = np.nan

    # Maximum drawdown
    dd = drawdown_series(clean)
    max_dd = float(dd.min() * 100)  # percent (negative)

    # Calmar
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else np.nan

    # Higher moments
    skew = float(clean.skew())
    kurt = float(clean.kurtosis())  # excess kurtosis

    # VaR and CVaR at 5%
    var_5 = float(np.percentile(clean, 5) * 100)
    cvar_5 = float(clean[clean <= np.percentile(clean, 5)].mean() * 100)

    return {
        "ann_return":  round(float(ann_ret), 4),
        "ann_vol":     round(ann_vol, 4),
        "sharpe":      round(sharpe, 4),
        "sortino":     round(sortino, 4) if not np.isnan(sortino) else np.nan,
        "max_dd":      round(max_dd, 4),
        "calmar":      round(calmar, 4) if not np.isnan(calmar) else np.nan,
        "skew":        round(skew, 4),
        "kurtosis":    round(kurt, 4),
        "var_5pct":    round(var_5, 4),
        "cvar_5pct":   round(cvar_5, 4),
        "n_days":      n,
    }


def drawdown_series(returns: pd.Series) -> pd.Series:
    """Compute the drawdown series from daily returns.

    The drawdown at time t is defined as:
        DD_t = Wealth_t / max(Wealth_{0..t}) - 1

    Args:
        returns: Daily return series.

    Returns:
        pd.Series of drawdown values (non-positive, ranging from 0 to -1).
    """
    clean = returns.dropna()
    wealth = (1 + clean).cumprod()
    peak = wealth.cummax()
    dd = wealth / peak - 1
    dd.name = "drawdown"
    return dd


# ---------------------------------------------------------------------------
# Conditional / regime performance
# ---------------------------------------------------------------------------

def conditional_performance(
    returns: pd.Series,
    regime_series: pd.Series,
    rf: float = 0.02,
) -> pd.DataFrame:
    """Compute performance metrics for each macro regime.

    Args:
        returns: Daily return series.
        regime_series: Series of regime labels. Can be daily or monthly;
            if monthly, each month's label is applied to all trading days
            in that month.
        rf: Annualised risk-free rate.

    Returns:
        DataFrame with regimes as rows and metrics as columns.
        Rows follow the canonical regime order; regimes with no data have NaN.
    """
    # Map regime labels to daily frequency
    if regime_series.index.freqstr in ("ME", "M", "MS") if hasattr(
        regime_series.index, "freqstr"
    ) else True:
        # Monthly regime → expand to daily by forward-fill
        daily_regime = regime_series.reindex(returns.index, method="ffill")
    else:
        daily_regime = regime_series.reindex(returns.index)

    records: Dict[str, Dict] = {}
    for regime in REGIME_LABELS:
        mask = daily_regime == regime
        sub = returns[mask]
        if len(sub) == 0:
            records[regime] = {k: np.nan for k in [
                "ann_return", "ann_vol", "sharpe", "sortino", "max_dd",
                "calmar", "skew", "kurtosis", "var_5pct", "cvar_5pct", "n_days",
            ]}
        else:
            records[regime] = performance_summary(sub, rf=rf)

    df = pd.DataFrame(records).T
    df.index.name = "Regime"
    return df.reindex(REGIME_LABELS)


# ---------------------------------------------------------------------------
# Rolling risk contributions
# ---------------------------------------------------------------------------

def rolling_risk_contributions(
    weights_history: pd.DataFrame,
    prices: pd.DataFrame,
    lookback_days: int = 63,
) -> pd.DataFrame:
    """Compute risk contributions at each rebalance date.

    Args:
        weights_history: DataFrame of asset weights at each rebalance date
            (index = rebalance dates, columns = tickers).
        prices: Daily price DataFrame (for computing trailing covariance).
        lookback_days: Rolling window for covariance (default 63 days).

    Returns:
        DataFrame of percentage risk contributions at each rebalance date
        (same shape as weights_history).
    """
    from .risk_parity import compute_risk_contributions, sample_covariance  # noqa: PLC0415

    daily_returns = prices.pct_change()
    records: Dict[pd.Timestamp, pd.Series] = {}

    for date in weights_history.index:
        w = weights_history.loc[date].dropna()
        w = w[w > 0]
        assets = w.index.tolist()

        ret_window = daily_returns.loc[:date, assets].dropna(how="all").tail(lookback_days)
        if len(ret_window) < 2:
            records[date] = pd.Series(
                np.ones(len(assets)) / len(assets), index=assets
            )
            continue

        cov = sample_covariance(ret_window)
        rc = compute_risk_contributions(w, cov)
        records[date] = rc

    df = pd.DataFrame(records).T.reindex(columns=prices.columns).fillna(0.0)
    df.index.name = "date"
    return df


# ---------------------------------------------------------------------------
# Comparison table
# ---------------------------------------------------------------------------

def comparison_table(
    results_dict: Dict[str, "BacktestResult"],  # noqa: F821
    rf: float = 0.02,
) -> pd.DataFrame:
    """Build a performance comparison table across strategies.

    Args:
        results_dict: Dict mapping strategy label → BacktestResult.
        rf: Annualised risk-free rate.

    Returns:
        DataFrame with strategies as rows and metrics as columns.
    """
    records: Dict[str, Dict] = {}
    for label, result in results_dict.items():
        records[label] = performance_summary(result.returns, rf=rf)

    df = pd.DataFrame(records).T
    df.index.name = "Strategy"
    return df


# ---------------------------------------------------------------------------
# Regime transition analysis
# ---------------------------------------------------------------------------

def regime_transition_analysis(
    regime_series: pd.Series,
    returns: pd.Series,
    window_months: int = 3,
    rf: float = 0.02,
) -> pd.DataFrame:
    """Compute performance in the first N months after each regime transition.

    A transition occurs whenever the regime label changes. For each
    transition, we collect daily returns in the following ``window_months``
    calendar months and compute a performance summary.

    Args:
        regime_series: Monthly regime label series.
        returns: Daily return series (from back-test).
        window_months: Number of months after transition to analyse.
        rf: Annualised risk-free rate.

    Returns:
        DataFrame with columns ["from_regime", "to_regime", "start_date",
        "end_date", "n_days", "ann_return", "ann_vol", "sharpe", "max_dd"].
    """
    clean = regime_series.dropna()
    transitions = []

    for i in range(1, len(clean)):
        prev_label = clean.iloc[i - 1]
        curr_label = clean.iloc[i]
        if prev_label != curr_label:
            transition_date = clean.index[i]
            end_date = transition_date + pd.DateOffset(months=window_months)
            end_date = min(end_date, returns.index[-1])

            sub_ret = returns.loc[transition_date:end_date]
            if sub_ret.empty:
                continue

            metrics = performance_summary(sub_ret, rf=rf)
            row = {
                "from_regime": prev_label,
                "to_regime": curr_label,
                "start_date": transition_date.date(),
                "end_date": end_date.date(),
            }
            row.update({k: metrics[k] for k in ["n_days", "ann_return", "ann_vol", "sharpe", "max_dd"]})
            transitions.append(row)

    if not transitions:
        return pd.DataFrame()

    return pd.DataFrame(transitions)


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def plot_cumulative_returns(
    returns_dict: Dict[str, pd.Series],
    figsize: tuple = (14, 5),
    title: str = "Cumulative Returns",
    log_scale: bool = False,
) -> plt.Figure:
    """Plot cumulative (wealth-index) returns for multiple strategies.

    Args:
        returns_dict: Dict of strategy name → daily return series.
        figsize: Figure dimensions.
        title: Plot title.
        log_scale: If True, use a log y-axis.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    for label, ret in returns_dict.items():
        wealth = (1 + ret.dropna()).cumprod()
        ax.plot(wealth.index, wealth.values, linewidth=1.5, label=label)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Growth of $1", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    if log_scale:
        ax.set_yscale("log")
    fig.tight_layout()
    return fig  # type: ignore[return-value]


def plot_drawdowns(
    returns_dict: Dict[str, pd.Series],
    figsize: tuple = (14, 4),
    title: str = "Drawdowns",
) -> plt.Figure:
    """Plot drawdown series for multiple strategies.

    Args:
        returns_dict: Dict of strategy name → daily return series.
        figsize: Figure dimensions.
        title: Plot title.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    for label, ret in returns_dict.items():
        dd = drawdown_series(ret.dropna())
        ax.fill_between(dd.index, dd.values * 100, 0, alpha=0.4, label=label)

    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Drawdown (%)", fontsize=10)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig  # type: ignore[return-value]


def plot_weights_history(
    weights_history: pd.DataFrame,
    title: str = "Portfolio Weights Over Time",
    figsize: tuple = (14, 5),
) -> plt.Figure:
    """Plot stacked area chart of portfolio weights over time.

    Args:
        weights_history: DataFrame of weights at each rebalance date
            (index = dates, columns = tickers).
        title: Plot title.
        figsize: Figure dimensions.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.stackplot(
        weights_history.index,
        [weights_history[c].values for c in weights_history.columns],
        labels=weights_history.columns.tolist(),
        alpha=0.8,
    )
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Weight", fontsize=10)
    ax.legend(loc="upper left", fontsize=8, ncol=4)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return fig  # type: ignore[return-value]


def plot_risk_contributions(
    rc_history: pd.DataFrame,
    title: str = "Risk Contributions Over Time",
    figsize: tuple = (14, 5),
) -> plt.Figure:
    """Plot stacked area chart of risk contributions over time.

    Args:
        rc_history: DataFrame of % risk contributions at each rebalance date.
        title: Plot title.
        figsize: Figure dimensions.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)
    ax.stackplot(
        rc_history.index,
        [rc_history[c].values for c in rc_history.columns],
        labels=rc_history.columns.tolist(),
        alpha=0.8,
    )
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1.0))
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel("Risk Contribution", fontsize=10)
    ax.legend(loc="upper left", fontsize=8, ncol=4)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    return fig  # type: ignore[return-value]


def plot_correlation_matrix(
    returns: pd.DataFrame,
    figsize: tuple = (9, 7),
    title: str = "Asset Return Correlation Matrix",
) -> plt.Figure:
    """Plot a seaborn heatmap of the correlation matrix.

    Args:
        returns: DataFrame of asset returns (columns = tickers).
        figsize: Figure dimensions.
        title: Plot title.

    Returns:
        matplotlib Figure.
    """
    corr = returns.dropna().corr()
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdYlGn",
        vmin=-1,
        vmax=1,
        center=0,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_title(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig  # type: ignore[return-value]


def plot_regime_sharpe_bars(
    conditional_perf: pd.DataFrame,
    strategy_name: str = "Strategy",
    figsize: tuple = (8, 4),
) -> plt.Figure:
    """Bar chart of Sharpe ratios by regime.

    Args:
        conditional_perf: DataFrame from ``conditional_performance()``
            (regimes as rows, metrics as columns).
        strategy_name: Label for the chart title.
        figsize: Figure dimensions.

    Returns:
        matplotlib Figure.
    """
    fig, ax = plt.subplots(figsize=figsize)

    sharpes = conditional_perf["sharpe"].reindex(REGIME_LABELS)
    colors = [REGIME_COLORS.get(r, "#aaaaaa") for r in sharpes.index]
    bars = ax.bar(sharpes.index, sharpes.values, color=colors, alpha=0.85, width=0.5)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_title(f"Sharpe Ratio by Regime — {strategy_name}", fontsize=11, fontweight="bold")
    ax.set_ylabel("Sharpe Ratio", fontsize=10)
    ax.set_xlabel("Macro Regime", fontsize=10)

    for bar, val in zip(bars, sharpes.values):
        if not np.isnan(val):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.02 * np.sign(bar.get_height()),
                f"{val:.2f}",
                ha="center", va="bottom", fontsize=9,
            )

    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig  # type: ignore[return-value]


def plot_stress_period(
    stress_periods: Dict[str, tuple],
    returns_dict: Dict[str, pd.Series],
    regime_series: pd.Series,
    figsize: tuple = (14, 10),
) -> plt.Figure:
    """Plot cumulative returns and drawdowns for each named stress period.

    Args:
        stress_periods: Dict of {name: (start_date_str, end_date_str)}.
        returns_dict: Dict of strategy returns.
        regime_series: Monthly regime labels.
        figsize: Overall figure size.

    Returns:
        matplotlib Figure with 2 subplots per stress period.
    """
    from .macro_regimes import plot_regime_timeline  # noqa: PLC0415

    n = len(stress_periods)
    fig, axes = plt.subplots(n, 2, figsize=figsize)
    if n == 1:
        axes = axes[np.newaxis, :]

    for row_idx, (period_name, (start, end)) in enumerate(stress_periods.items()):
        ax_cum, ax_dd = axes[row_idx]

        for label, ret in returns_dict.items():
            sub = ret.loc[start:end].dropna()
            if sub.empty:
                continue
            wealth = (1 + sub).cumprod()
            ax_cum.plot(wealth.index, wealth.values, label=label, linewidth=1.2)
            dd = drawdown_series(sub)
            ax_dd.fill_between(dd.index, dd.values * 100, 0, alpha=0.4, label=label)

        ax_cum.set_title(f"{period_name} — Cumulative Return", fontsize=10, fontweight="bold")
        ax_cum.legend(fontsize=7)
        ax_cum.grid(True, alpha=0.3)

        ax_dd.set_title(f"{period_name} — Drawdowns", fontsize=10, fontweight="bold")
        ax_dd.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax_dd.legend(fontsize=7)
        ax_dd.grid(True, alpha=0.3)

    fig.tight_layout()
    return fig  # type: ignore[return-value]
