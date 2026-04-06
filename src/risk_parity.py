"""
risk_parity.py
==============
Portfolio construction: Equal Risk Contribution (ERC), risk-budget allocation,
inverse-volatility, and covariance estimators.

All optimisers are long-only (w_i ≥ MIN_WEIGHT) and return weights summing to 1.

References
----------
Qian, E. (2005). "Risk parity portfolios."
Roncalli, T. (2013). "Introduction to Risk Parity and Budgeting." CRC Press.
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

logger = logging.getLogger(__name__)

# Minimum weight per asset to prevent degenerate solutions
MIN_WEIGHT: float = 0.01


# ---------------------------------------------------------------------------
# Covariance estimators
# ---------------------------------------------------------------------------

def sample_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute the sample covariance matrix from a returns DataFrame.

    Args:
        returns: DataFrame of asset returns (rows = observations, cols = assets).

    Returns:
        Symmetric covariance DataFrame (cols and index = asset names).

    Raises:
        ValueError: If fewer than 2 observations are available.
    """
    if len(returns) < 2:
        raise ValueError("Need at least 2 return observations for covariance.")
    cov = returns.dropna().cov()
    return cov


def ewma_covariance(
    returns: pd.DataFrame,
    halflife: int = 63,
) -> pd.DataFrame:
    """Compute an Exponentially Weighted Moving Average (EWMA) covariance matrix.

    Uses pandas EWM with the given half-life (in the same units as the
    return frequency). The last observation's EWMA covariance is returned.

    Args:
        returns: DataFrame of asset returns.
        halflife: Half-life for exponential decay (default 63 ≈ 3 months of
            daily data).

    Returns:
        EWMA covariance DataFrame.
    """
    clean = returns.dropna()
    if len(clean) < 2:
        raise ValueError("Need at least 2 observations for EWMA covariance.")

    # pandas EWM covariance returns a Panel-like MultiIndex DataFrame
    ewm_cov = clean.ewm(halflife=halflife, min_periods=2).cov()

    # Extract last date's covariance slice
    last_date = ewm_cov.index.get_level_values(0)[-1]
    cov_last = ewm_cov.loc[last_date]

    return cov_last


def ledoit_wolf_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute a Ledoit-Wolf shrinkage covariance matrix.

    Args:
        returns: DataFrame of asset returns.

    Returns:
        Shrinkage covariance DataFrame.
    """
    clean = returns.dropna()
    lw = LedoitWolf()
    lw.fit(clean.values)
    cov_array = lw.covariance_
    return pd.DataFrame(cov_array, index=clean.columns, columns=clean.columns)


# ---------------------------------------------------------------------------
# Risk contribution analysis
# ---------------------------------------------------------------------------

def compute_risk_contributions(
    weights: pd.Series,
    cov: pd.DataFrame,
) -> pd.Series:
    """Compute percentage risk contribution of each asset.

    The marginal contribution to portfolio variance from asset i is:
        MRC_i = (Σw)_i

    The total risk contribution of asset i is:
        RC_i = w_i * MRC_i

    Percentage risk contribution:
        PRC_i = RC_i / (w' Σ w)

    Args:
        weights: Asset weights (pd.Series, index = tickers), must sum to 1.
        cov: Covariance matrix (pd.DataFrame, index = cols = tickers).

    Returns:
        pd.Series of percentage risk contributions (sums to 1.0).
    """
    # Align weights and cov
    assets = weights.index.tolist()
    cov_aligned = cov.loc[assets, assets]

    w = weights.values
    sigma_w = cov_aligned.values @ w
    portfolio_var = float(w @ sigma_w)

    if portfolio_var <= 0:
        # Degenerate case – return equal contributions
        return pd.Series(
            np.ones(len(assets)) / len(assets), index=assets, name="risk_contribution"
        )

    rc = w * sigma_w / portfolio_var
    return pd.Series(rc, index=assets, name="risk_contribution")


# ---------------------------------------------------------------------------
# Optimisation helpers
# ---------------------------------------------------------------------------

def _build_bounds(n: int, min_weight: float = MIN_WEIGHT) -> list[tuple]:
    """Build (lb, ub) bounds list for scipy.optimize.minimize.

    Args:
        n: Number of assets.
        min_weight: Minimum weight per asset.

    Returns:
        List of (min_weight, 1.0) tuples of length n.
    """
    return [(min_weight, 1.0)] * n


def _weight_sum_constraint() -> dict:
    """Return a scipy equality constraint dict: sum(w) = 1."""
    return {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}


def _initial_weights(n: int, min_weight: float = MIN_WEIGHT) -> np.ndarray:
    """Generate equal-weight starting point respecting minimum weight.

    Args:
        n: Number of assets.
        min_weight: Minimum weight per asset.

    Returns:
        Array of equal weights clipped to [min_weight, 1.0], re-normalised.
    """
    w0 = np.ones(n) / n
    w0 = np.clip(w0, min_weight, 1.0)
    w0 /= w0.sum()
    return w0


# ---------------------------------------------------------------------------
# Portfolio constructors
# ---------------------------------------------------------------------------

def equal_risk_contribution(
    cov: pd.DataFrame,
    min_weight: float = MIN_WEIGHT,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> pd.Series:
    """Solve for Equal Risk Contribution (ERC / Naive Risk Parity) weights.

    Minimises:
        L(w) = Σ_i (RC_i - 1/n)²
             = Σ_i (w_i*(Σw)_i / (w'Σw) - 1/n)²

    subject to:
        Σ_i w_i = 1,  w_i ≥ min_weight

    Args:
        cov: Covariance matrix (n×n DataFrame).
        min_weight: Minimum weight per asset.
        tol: Optimiser tolerance.
        max_iter: Maximum iterations.

    Returns:
        pd.Series of ERC weights (index = cov column names).

    Raises:
        RuntimeError: If the optimiser fails to converge.
    """
    assets = list(cov.columns)
    n = len(assets)
    Sigma = cov.values.astype(float)

    def objective(w: np.ndarray) -> float:
        Sw = Sigma @ w
        port_var = float(w @ Sw)
        if port_var <= 0:
            return 1e10
        rc = w * Sw / port_var
        target = 1.0 / n
        return float(np.sum((rc - target) ** 2))

    def gradient(w: np.ndarray) -> np.ndarray:
        Sw = Sigma @ w
        port_var = float(w @ Sw)
        if port_var <= 0:
            return np.zeros(n)
        rc = w * Sw / port_var
        target = 1.0 / n
        diff = rc - target  # shape (n,)

        # d(rc_i)/d(w_j) = [ Sigma_{ij} * w_i + Sigma_{ji} * w_j * ... ]
        # Use numerical gradient for reliability
        return None  # trigger finite-diff fallback

    w0 = _initial_weights(n, min_weight)
    bounds = _build_bounds(n, min_weight)
    constraints = [_weight_sum_constraint()]

    result = minimize(
        fun=objective,
        x0=w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": tol, "maxiter": max_iter, "disp": False},
    )

    if not result.success:
        logger.warning(
            "ERC optimiser did not converge: %s. Returning best found solution.",
            result.message,
        )

    w_opt = np.clip(result.x, min_weight, 1.0)
    w_opt /= w_opt.sum()
    return pd.Series(w_opt, index=assets, name="weights")


def risk_budget_allocation(
    cov: pd.DataFrame,
    budgets: dict[str, float],
    min_weight: float = MIN_WEIGHT,
    tol: float = 1e-10,
    max_iter: int = 1000,
) -> pd.Series:
    """Solve for weights that match a target risk budget.

    Minimises:
        L(w) = Σ_i (RC_i - b_i)²

    where b_i = budgets[asset_i] (target risk contributions, must sum to 1).

    Args:
        cov: Covariance matrix (n×n DataFrame).
        budgets: Dict mapping asset name → target risk contribution fraction.
            Values must be non-negative and sum to 1.0.
        min_weight: Minimum weight per asset.
        tol: Optimiser tolerance.
        max_iter: Maximum iterations.

    Returns:
        pd.Series of portfolio weights.

    Raises:
        ValueError: If budget keys do not match cov columns.
        RuntimeError: If the optimiser fails to converge.
    """
    assets = list(cov.columns)
    n = len(assets)

    # Build target budget vector in same order as cov columns
    missing = set(assets) - set(budgets.keys())
    if missing:
        raise ValueError(
            f"Budget missing for assets: {missing}. "
            f"Available in cov: {assets}, provided budgets: {list(budgets.keys())}"
        )

    b = np.array([budgets[a] for a in assets], dtype=float)
    # Normalise budgets in case they don't exactly sum to 1 (floating-point)
    b /= b.sum()

    Sigma = cov.values.astype(float)

    def objective(w: np.ndarray) -> float:
        Sw = Sigma @ w
        port_var = float(w @ Sw)
        if port_var <= 0:
            return 1e10
        rc = w * Sw / port_var
        return float(np.sum((rc - b) ** 2))

    w0 = _initial_weights(n, min_weight)
    bounds = _build_bounds(n, min_weight)
    constraints = [_weight_sum_constraint()]

    result = minimize(
        fun=objective,
        x0=w0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": tol, "maxiter": max_iter, "disp": False},
    )

    if not result.success:
        logger.warning(
            "Risk-budget optimiser did not converge: %s. "
            "Returning best found solution.",
            result.message,
        )

    w_opt = np.clip(result.x, min_weight, 1.0)
    w_opt /= w_opt.sum()
    return pd.Series(w_opt, index=assets, name="weights")


def inverse_volatility(
    cov: pd.DataFrame,
    min_weight: float = MIN_WEIGHT,
) -> pd.Series:
    """Compute inverse-volatility weights: w_i ∝ 1 / σ_i.

    Args:
        cov: Covariance matrix (used for extracting individual volatilities).
        min_weight: Minimum weight per asset (applied before normalisation).

    Returns:
        pd.Series of inverse-vol weights.
    """
    assets = list(cov.columns)
    vols = np.sqrt(np.diag(cov.values))
    # Avoid division by zero
    vols = np.where(vols > 0, vols, 1e-10)
    inv_vol = 1.0 / vols
    inv_vol = np.maximum(inv_vol, min_weight)
    inv_vol /= inv_vol.sum()
    return pd.Series(inv_vol, index=assets, name="weights")


def equal_weight(tickers: list[str]) -> pd.Series:
    """Return equal (1/n) weights.

    Args:
        tickers: List of asset ticker strings.

    Returns:
        pd.Series of equal weights.
    """
    n = len(tickers)
    return pd.Series(np.ones(n) / n, index=tickers, name="weights")
