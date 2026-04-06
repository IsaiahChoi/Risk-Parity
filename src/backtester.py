"""
backtester.py
=============
Regime-aware back-testing engine.

The ``RegimeAwareBacktester`` runs four strategy variants:
  1. Static Risk Parity  – ERC rebalanced monthly, ignores regimes.
  2. Regime-Tilted RP    – Risk-budget allocation driven by current regime.
  3. Inverse Volatility  – 1/σ weights, rebalanced monthly.
  4. Equal Weight        – 1/n, rebalanced monthly.

Transaction costs are applied as round-trip basis points on gross turnover.
No look-ahead: the regime used at rebalance date T is the regime from T-1
(caller must pass a pre-lagged regime series).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .risk_parity import (
    equal_risk_contribution,
    equal_weight,
    ewma_covariance,
    inverse_volatility,
    ledoit_wolf_covariance,
    risk_budget_allocation,
    sample_covariance,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration dataclass (mirrors config.py but self-contained for testing)
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    """Parameters controlling the back-test engine.

    Attributes:
        lookback_cov: Trailing window of daily returns used for covariance
            estimation (default 252 ≈ 1 year).
        transaction_cost_bps: One-way transaction cost in basis points
            (default 5 bps).
        min_weight: Minimum weight per asset in the optimiser (default 0.01).
        cov_estimator: One of "sample", "ewma", "ledoit_wolf".
        ewma_halflife: Half-life (days) for EWMA covariance (default 63).
    """

    lookback_cov: int = 252
    transaction_cost_bps: int = 5
    min_weight: float = 0.01
    cov_estimator: str = "sample"  # "sample" | "ewma" | "ledoit_wolf"
    ewma_halflife: int = 63


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class BacktestResult:
    """Container for back-test outputs.

    Attributes:
        name: Strategy name.
        returns: Daily return series.
        weights_history: DataFrame of weights at each rebalance date.
        turnover: Series of one-way turnover at each rebalance date.
        regime_at_rebalance: Series of regime label used at each rebalance.
    """

    name: str
    returns: pd.Series
    weights_history: pd.DataFrame
    turnover: pd.Series
    regime_at_rebalance: Optional[pd.Series] = None


# ---------------------------------------------------------------------------
# Main back-tester class
# ---------------------------------------------------------------------------

class RegimeAwareBacktester:
    """Run portfolio back-tests on a multi-asset universe with regime overlays.

    Args:
        prices: Daily adjusted-close price DataFrame (index = dates,
            columns = tickers).
        regime_series: Monthly regime labels, **pre-lagged** to avoid
            look-ahead bias. Index is month-end dates; values are strings
            like "Goldilocks" etc. (or NaN for warm-up period).
        config: BacktestConfig instance (defaults if not provided).

    Attributes:
        prices: Stored daily prices.
        regime_series: Stored monthly regime labels.
        cfg: BacktestConfig.
        tickers: Ordered list of tickers from prices.columns.
        rebalance_dates: Month-end dates within the price history.
    """

    def __init__(
        self,
        prices: pd.DataFrame,
        regime_series: pd.Series,
        config: Optional[BacktestConfig] = None,
    ) -> None:
        self.prices = prices
        self.regime_series = regime_series
        self.cfg = config or BacktestConfig()
        self.tickers: List[str] = list(prices.columns)

        # Compute rebalance dates (month-end dates present in price index)
        month_ends = prices.resample("ME").last().index
        self.rebalance_dates: pd.DatetimeIndex = month_ends[
            month_ends >= prices.index[0]
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_covariance(self, daily_returns: pd.DataFrame) -> pd.DataFrame:
        """Estimate covariance using the configured estimator.

        Args:
            daily_returns: Tail of daily returns up to current rebalance date.

        Returns:
            Covariance DataFrame.
        """
        if len(daily_returns) < 2:
            # Fallback to identity – should not happen in normal runs
            n = len(self.tickers)
            return pd.DataFrame(
                np.eye(n), index=self.tickers, columns=self.tickers
            )

        estimator = self.cfg.cov_estimator
        if estimator == "ewma":
            return ewma_covariance(daily_returns, halflife=self.cfg.ewma_halflife)
        elif estimator == "ledoit_wolf":
            return ledoit_wolf_covariance(daily_returns)
        else:
            return sample_covariance(daily_returns)

    def _get_regime(self, rebalance_date: pd.Timestamp) -> Optional[str]:
        """Look up the (pre-lagged) regime for a rebalance date.

        The regime series is at monthly frequency. We find the most recent
        month-end observation on or before the rebalance date.

        Args:
            rebalance_date: The rebalance date.

        Returns:
            Regime string, or None if not available (warm-up period).
        """
        available = self.regime_series.dropna()
        prior = available[available.index <= rebalance_date]
        if prior.empty:
            return None
        return str(prior.iloc[-1])

    def _compute_returns(
        self,
        weights: pd.Series,
        date_from: pd.Timestamp,
        date_to: pd.Timestamp,
        prev_weights: Optional[pd.Series],
    ) -> tuple[pd.Series, float]:
        """Compute daily portfolio returns in (date_from, date_to] interval.

        Transaction costs are deducted on the first day of each period.

        Args:
            weights: Target weights after rebalancing.
            date_from: Start of the holding period (exclusive).
            date_to: End of the holding period (inclusive).
            prev_weights: Weights from the previous period (for turnover).

        Returns:
            Tuple of (daily_return_series, turnover).
        """
        daily_ret = self.prices.pct_change()
        mask = (daily_ret.index > date_from) & (daily_ret.index <= date_to)
        period_ret = daily_ret.loc[mask]

        if period_ret.empty:
            return pd.Series(dtype=float), 0.0

        # Gross portfolio return per day
        port_ret = (period_ret * weights.values).sum(axis=1)

        # Turnover = sum of absolute weight changes (one-way)
        if prev_weights is not None:
            turnover = float(np.abs(weights.values - prev_weights.values).sum() / 2)
        else:
            turnover = float(weights.values.sum())  # First period: full investment

        # Deduct transaction cost on first day
        tc_pct = turnover * self.cfg.transaction_cost_bps / 10_000
        port_ret.iloc[0] -= tc_pct

        return port_ret, turnover

    def _run_strategy(
        self,
        name: str,
        weight_fn,  # Callable[[pd.DataFrame, Optional[str]], pd.Series]
    ) -> BacktestResult:
        """Generic back-test loop.

        Args:
            name: Strategy label.
            weight_fn: Function ``(trailing_daily_returns, regime_label)``
                that returns a pd.Series of weights.

        Returns:
            BacktestResult.
        """
        all_returns: list[pd.Series] = []
        weights_records: dict[pd.Timestamp, pd.Series] = {}
        turnover_records: dict[pd.Timestamp, float] = {}
        regime_records: dict[pd.Timestamp, Optional[str]] = {}

        prev_weights: Optional[pd.Series] = None
        daily_returns = self.prices.pct_change()

        rebalance_list = sorted(self.rebalance_dates)

        for i, reb_date in enumerate(rebalance_list):
            # Trailing daily returns ending on this rebalance date
            lb = self.cfg.lookback_cov
            ret_window = daily_returns.loc[:reb_date].dropna(how="all").tail(lb)

            if len(ret_window) < 2:
                continue

            # Current regime (pre-lagged)
            regime = self._get_regime(reb_date)
            regime_records[reb_date] = regime

            # Compute weights
            try:
                weights = weight_fn(ret_window, regime)
            except Exception as e:
                logger.warning(
                    "Weight computation failed at %s for %s: %s. "
                    "Falling back to equal weight.",
                    reb_date.date(),
                    name,
                    e,
                )
                weights = equal_weight(self.tickers)

            weights_records[reb_date] = weights

            # Holding period: (reb_date, next_reb_date]
            next_reb = rebalance_list[i + 1] if i + 1 < len(rebalance_list) else self.prices.index[-1]

            period_returns, turnover = self._compute_returns(
                weights, reb_date, next_reb, prev_weights
            )
            turnover_records[reb_date] = turnover

            if not period_returns.empty:
                all_returns.append(period_returns)

            prev_weights = weights

        combined_returns = pd.concat(all_returns).sort_index() if all_returns else pd.Series(dtype=float)
        combined_returns.name = name

        weights_df = pd.DataFrame(weights_records).T
        weights_df.index.name = "date"

        turnover_series = pd.Series(turnover_records, name="turnover")
        regime_series = pd.Series(regime_records, name="regime")

        logger.info(
            "Strategy '%s' complete: %d trading days, avg daily ret = %.4f%%",
            name,
            len(combined_returns),
            combined_returns.mean() * 100 if not combined_returns.empty else 0.0,
        )

        return BacktestResult(
            name=name,
            returns=combined_returns,
            weights_history=weights_df,
            turnover=turnover_series,
            regime_at_rebalance=regime_series,
        )

    # ------------------------------------------------------------------
    # Strategy implementations
    # ------------------------------------------------------------------

    def run_static_risk_parity(self) -> BacktestResult:
        """Run the benchmark static ERC strategy (ignores macro regimes).

        Weights are recomputed monthly using the trailing covariance window.
        The configured covariance estimator (sample / EWMA / Ledoit-Wolf) is used.

        Returns:
            BacktestResult for the static risk parity strategy.
        """
        def weight_fn(ret_window: pd.DataFrame, regime: Optional[str]) -> pd.Series:
            cov = self._get_covariance(ret_window)
            return equal_risk_contribution(cov, min_weight=self.cfg.min_weight)

        return self._run_strategy("Static Risk Parity", weight_fn)

    def run_regime_tilted(
        self,
        regime_budgets: Dict[str, Dict[str, float]],
        fallback: str = "erc",
    ) -> BacktestResult:
        """Run the regime-tilted risk-budget strategy.

        At each rebalance date the current (pre-lagged) regime is used to
        select a set of target risk contributions from ``regime_budgets``.
        The optimiser then finds weights matching those contributions.

        When the regime is unknown (warm-up period) or not in
        ``regime_budgets``, the strategy falls back to ERC.

        Args:
            regime_budgets: Dict mapping regime label → {ticker: risk budget}.
                Budget values must sum to 1.0 for each regime.
            fallback: "erc" to use ERC when regime is unknown.

        Returns:
            BacktestResult for the regime-tilted strategy.
        """
        def weight_fn(ret_window: pd.DataFrame, regime: Optional[str]) -> pd.Series:
            cov = self._get_covariance(ret_window)

            if regime is not None and regime in regime_budgets:
                budgets = regime_budgets[regime]
                # Restrict budgets to assets present in cov
                budgets_filtered = {t: budgets[t] for t in self.tickers if t in budgets}
                # Re-normalise
                total = sum(budgets_filtered.values())
                budgets_norm = {k: v / total for k, v in budgets_filtered.items()}
                return risk_budget_allocation(
                    cov, budgets_norm, min_weight=self.cfg.min_weight
                )
            else:
                # Warm-up or missing regime → ERC
                return equal_risk_contribution(cov, min_weight=self.cfg.min_weight)

        return self._run_strategy("Regime-Tilted Risk Parity", weight_fn)

    def run_inverse_vol(self) -> BacktestResult:
        """Run the inverse-volatility baseline strategy.

        Weights are proportional to 1/σ_i, rebalanced monthly.

        Returns:
            BacktestResult for the inverse-vol strategy.
        """
        def weight_fn(ret_window: pd.DataFrame, regime: Optional[str]) -> pd.Series:
            cov = self._get_covariance(ret_window)
            return inverse_volatility(cov, min_weight=self.cfg.min_weight)

        return self._run_strategy("Inverse Volatility", weight_fn)

    def run_equal_weight(self) -> BacktestResult:
        """Run the equal-weight (1/n) baseline strategy.

        Weights are fixed at 1/n for all assets, rebalanced monthly back
        to equal weight.

        Returns:
            BacktestResult for the equal-weight strategy.
        """
        def weight_fn(ret_window: pd.DataFrame, regime: Optional[str]) -> pd.Series:
            return equal_weight(self.tickers)

        return self._run_strategy("Equal Weight", weight_fn)

    def run_sixty_forty(
        self,
        equity_ticker: str = "SPY",
        bond_ticker: str = "TLT",
    ) -> BacktestResult:
        """Run a 60/40 equity-bond benchmark strategy.

        Args:
            equity_ticker: Ticker for the equity leg (default "SPY").
            bond_ticker: Ticker for the bond leg (default "TLT").

        Returns:
            BacktestResult for the 60/40 strategy.
        """
        if equity_ticker not in self.tickers or bond_ticker not in self.tickers:
            raise ValueError(
                f"60/40 requires '{equity_ticker}' and '{bond_ticker}' in the universe."
            )

        def weight_fn(ret_window: pd.DataFrame, regime: Optional[str]) -> pd.Series:
            w = {t: 0.0 for t in self.tickers}
            w[equity_ticker] = 0.60
            w[bond_ticker] = 0.40
            return pd.Series(w, name="weights")

        return self._run_strategy("60/40", weight_fn)

    # ------------------------------------------------------------------
    # Batch runner
    # ------------------------------------------------------------------

    def run_all(
        self,
        regime_budgets: Optional[Dict[str, Dict[str, float]]] = None,
    ) -> Dict[str, BacktestResult]:
        """Run all four strategies and return results as a dict.

        Args:
            regime_budgets: Optional regime budgets for the tilted strategy.
                If None, the regime-tilted strategy is skipped.

        Returns:
            Dict mapping strategy name → BacktestResult.
        """
        results: Dict[str, BacktestResult] = {}

        logger.info("Running Static Risk Parity …")
        results["static_rp"] = self.run_static_risk_parity()

        logger.info("Running Inverse Volatility …")
        results["inv_vol"] = self.run_inverse_vol()

        logger.info("Running Equal Weight …")
        results["equal_weight"] = self.run_equal_weight()

        if "SPY" in self.tickers and "TLT" in self.tickers:
            logger.info("Running 60/40 …")
            results["sixty_forty"] = self.run_sixty_forty()

        if regime_budgets is not None:
            logger.info("Running Regime-Tilted Risk Parity …")
            results["regime_tilted"] = self.run_regime_tilted(regime_budgets)

        return results
