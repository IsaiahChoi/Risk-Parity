"""
tests/test_risk_parity.py
=========================
Unit tests for risk_parity.py.

Run with:
    pytest tests/test_risk_parity.py -v
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from src.risk_parity import (
    compute_risk_contributions,
    equal_risk_contribution,
    equal_weight,
    ewma_covariance,
    inverse_volatility,
    ledoit_wolf_covariance,
    risk_budget_allocation,
    sample_covariance,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TICKERS = ["SPY", "EFA", "EEM", "TLT", "TIP", "GSG", "GLD", "VNQ"]
N = len(TICKERS)


def identity_cov() -> pd.DataFrame:
    """Return the N×N identity covariance matrix."""
    cov = pd.DataFrame(np.eye(N), index=TICKERS, columns=TICKERS)
    return cov


def diagonal_cov(vols: list[float] | None = None) -> pd.DataFrame:
    """Return a diagonal covariance matrix with given volatilities."""
    if vols is None:
        vols = [0.15, 0.18, 0.22, 0.08, 0.06, 0.25, 0.16, 0.20]
    assert len(vols) == N
    variances = [v ** 2 for v in vols]
    cov = pd.DataFrame(
        np.diag(variances), index=TICKERS, columns=TICKERS
    )
    return cov


def random_cov(seed: int = 42) -> pd.DataFrame:
    """Return a random positive-definite covariance matrix."""
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((N, N))
    Sigma = A @ A.T / N + np.eye(N) * 0.01
    return pd.DataFrame(Sigma, index=TICKERS, columns=TICKERS)


def random_returns(n_obs: int = 300, seed: int = 42) -> pd.DataFrame:
    """Return a DataFrame of random daily returns."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2020-01-01", periods=n_obs, freq="B")
    data = rng.standard_normal((n_obs, N)) * 0.01
    return pd.DataFrame(data, index=idx, columns=TICKERS)


# ---------------------------------------------------------------------------
# sample_covariance
# ---------------------------------------------------------------------------

class TestSampleCovariance:
    def test_symmetric(self) -> None:
        """Covariance matrix must be symmetric."""
        ret = random_returns()
        cov = sample_covariance(ret)
        np.testing.assert_allclose(cov.values, cov.values.T, atol=1e-12)

    def test_positive_definite(self) -> None:
        """All eigenvalues should be positive (PD matrix)."""
        ret = random_returns()
        cov = sample_covariance(ret)
        eigvals = np.linalg.eigvalsh(cov.values)
        assert (eigvals > 0).all(), f"Non-positive eigenvalues: {eigvals[eigvals <= 0]}"

    def test_columns_match_tickers(self) -> None:
        """Covariance columns and index must match the return columns."""
        ret = random_returns()
        cov = sample_covariance(ret)
        assert list(cov.columns) == TICKERS
        assert list(cov.index) == TICKERS

    def test_insufficient_data_raises(self) -> None:
        """Should raise ValueError with fewer than 2 observations."""
        ret = random_returns().iloc[:1]
        with pytest.raises(ValueError, match="at least 2"):
            sample_covariance(ret)


# ---------------------------------------------------------------------------
# ewma_covariance
# ---------------------------------------------------------------------------

class TestEwmaCovariance:
    def test_symmetric(self) -> None:
        """EWMA covariance must be symmetric."""
        ret = random_returns()
        cov = ewma_covariance(ret, halflife=63)
        np.testing.assert_allclose(cov.values, cov.values.T, atol=1e-10)

    def test_shape(self) -> None:
        """EWMA covariance shape must be (N, N)."""
        ret = random_returns()
        cov = ewma_covariance(ret, halflife=63)
        assert cov.shape == (N, N)

    def test_columns_match(self) -> None:
        ret = random_returns()
        cov = ewma_covariance(ret, halflife=63)
        assert list(cov.columns) == TICKERS


# ---------------------------------------------------------------------------
# ledoit_wolf_covariance
# ---------------------------------------------------------------------------

class TestLedoitWolfCovariance:
    def test_symmetric(self) -> None:
        ret = random_returns()
        cov = ledoit_wolf_covariance(ret)
        np.testing.assert_allclose(cov.values, cov.values.T, atol=1e-10)

    def test_positive_semidefinite(self) -> None:
        ret = random_returns()
        cov = ledoit_wolf_covariance(ret)
        eigvals = np.linalg.eigvalsh(cov.values)
        assert (eigvals >= -1e-8).all()

    def test_columns_match(self) -> None:
        ret = random_returns()
        cov = ledoit_wolf_covariance(ret)
        assert list(cov.columns) == TICKERS


# ---------------------------------------------------------------------------
# compute_risk_contributions
# ---------------------------------------------------------------------------

class TestComputeRiskContributions:
    def test_sums_to_one(self) -> None:
        """Risk contributions must sum to 1.0."""
        cov = random_cov()
        w = equal_weight(TICKERS)
        rc = compute_risk_contributions(w, cov)
        assert abs(rc.sum() - 1.0) < 1e-8, f"RC sum = {rc.sum()}"

    def test_non_negative(self) -> None:
        """All risk contributions should be non-negative for long-only portfolios."""
        cov = random_cov()
        w = equal_weight(TICKERS)
        rc = compute_risk_contributions(w, cov)
        assert (rc >= -1e-10).all(), f"Negative risk contributions: {rc[rc < 0]}"

    def test_equal_weight_equal_vol_gives_equal_rc(self) -> None:
        """With identity covariance and equal weights, all RCs should be 1/N."""
        cov = identity_cov()
        w = equal_weight(TICKERS)
        rc = compute_risk_contributions(w, cov)
        expected = 1.0 / N
        np.testing.assert_allclose(rc.values, expected, atol=1e-10)

    def test_index_matches_assets(self) -> None:
        """Risk contribution index should match the weight index."""
        cov = random_cov()
        w = equal_weight(TICKERS)
        rc = compute_risk_contributions(w, cov)
        assert list(rc.index) == list(w.index)


# ---------------------------------------------------------------------------
# equal_risk_contribution
# ---------------------------------------------------------------------------

class TestEqualRiskContribution:
    def test_weights_sum_to_one(self) -> None:
        """ERC weights must sum to 1.0."""
        cov = random_cov()
        w = equal_risk_contribution(cov)
        assert abs(w.sum() - 1.0) < 1e-6, f"Weights sum to {w.sum()}"

    def test_weights_non_negative(self) -> None:
        """ERC weights must be non-negative."""
        cov = random_cov()
        w = equal_risk_contribution(cov)
        assert (w >= 0).all(), f"Negative weights: {w[w < 0]}"

    def test_identity_cov_gives_equal_weights(self) -> None:
        """With identity covariance, ERC should recover equal weights (1/N)."""
        cov = identity_cov()
        w = equal_risk_contribution(cov, min_weight=0.0)
        expected = 1.0 / N
        np.testing.assert_allclose(w.values, expected, atol=1e-4)

    def test_risk_contributions_equal_for_identity(self) -> None:
        """With identity covariance, risk contributions should all equal 1/N."""
        cov = identity_cov()
        w = equal_risk_contribution(cov)
        rc = compute_risk_contributions(w, cov)
        expected = 1.0 / N
        np.testing.assert_allclose(rc.values, expected, atol=1e-4)

    def test_risk_contributions_approx_equal_random_cov(self) -> None:
        """For a random covariance, ERC should achieve ~equal risk contributions."""
        cov = random_cov()
        w = equal_risk_contribution(cov)
        rc = compute_risk_contributions(w, cov)
        expected = 1.0 / N
        np.testing.assert_allclose(rc.values, expected, atol=1e-3)

    def test_rc_sum_to_one(self) -> None:
        """Risk contributions of ERC solution must sum to 1.0."""
        cov = random_cov()
        w = equal_risk_contribution(cov)
        rc = compute_risk_contributions(w, cov)
        assert abs(rc.sum() - 1.0) < 1e-6

    def test_min_weight_respected(self) -> None:
        """All weights must be ≥ min_weight."""
        min_w = 0.02
        cov = random_cov()
        w = equal_risk_contribution(cov, min_weight=min_w)
        assert (w >= min_w - 1e-8).all(), (
            f"Weight below min_weight={min_w}: {w[w < min_w]}"
        )

    def test_diagonal_cov_lower_vol_gets_higher_weight(self) -> None:
        """In a diagonal covariance, lower-vol assets should receive higher weight."""
        cov = diagonal_cov()
        w = equal_risk_contribution(cov)
        vols = pd.Series(
            [np.sqrt(cov.loc[t, t]) for t in TICKERS], index=TICKERS
        )
        # Pearson correlation between vol and weight should be negative
        corr = np.corrcoef(vols.values, w.values)[0, 1]
        assert corr < 0, (
            f"Expected negative vol-weight correlation, got {corr:.3f}"
        )


# ---------------------------------------------------------------------------
# risk_budget_allocation
# ---------------------------------------------------------------------------

class TestRiskBudgetAllocation:
    def get_equal_budgets(self) -> dict[str, float]:
        return {t: 1.0 / N for t in TICKERS}

    def get_skewed_budgets(self) -> dict[str, float]:
        budgets = {t: 0.1 for t in TICKERS}
        budgets["TLT"] = 0.3  # Overweight bonds
        budgets["SPY"] = 0.1 - (0.3 - 0.1) / (N - 1)  # keep sum=1
        # Simpler: just define valid budgets
        budgets = {
            "SPY": 0.05,
            "EFA": 0.05,
            "EEM": 0.05,
            "TLT": 0.40,
            "TIP": 0.20,
            "GSG": 0.05,
            "GLD": 0.10,
            "VNQ": 0.10,
        }
        return budgets

    def test_weights_sum_to_one(self) -> None:
        cov = random_cov()
        w = risk_budget_allocation(cov, self.get_equal_budgets())
        assert abs(w.sum() - 1.0) < 1e-6

    def test_weights_non_negative(self) -> None:
        cov = random_cov()
        w = risk_budget_allocation(cov, self.get_equal_budgets())
        assert (w >= 0).all()

    def test_equal_budget_matches_erc(self) -> None:
        """Equal risk budgets should produce the same solution as ERC."""
        cov = random_cov()
        w_rba = risk_budget_allocation(cov, self.get_equal_budgets())
        w_erc = equal_risk_contribution(cov)
        np.testing.assert_allclose(w_rba.values, w_erc.values, atol=1e-3)

    def test_skewed_budgets_achieve_target_rc(self) -> None:
        """Risk budget allocation should achieve approximate target RC."""
        cov = random_cov()
        budgets = self.get_skewed_budgets()
        w = risk_budget_allocation(cov, budgets)
        rc = compute_risk_contributions(w, cov)

        total_budget = sum(budgets.values())
        for asset, target in budgets.items():
            b_norm = target / total_budget
            np.testing.assert_allclose(
                rc[asset], b_norm, atol=0.03,
                err_msg=f"Asset {asset}: target RC={b_norm:.4f}, got {rc[asset]:.4f}"
            )

    def test_missing_budget_raises(self) -> None:
        """Should raise ValueError if a budget entry is missing for any asset."""
        cov = random_cov()
        incomplete_budgets = {t: 1.0 / N for t in TICKERS[:-1]}  # missing last ticker
        with pytest.raises(ValueError, match="Budget missing"):
            risk_budget_allocation(cov, incomplete_budgets)

    def test_rc_sums_to_one(self) -> None:
        cov = random_cov()
        w = risk_budget_allocation(cov, self.get_skewed_budgets())
        rc = compute_risk_contributions(w, cov)
        assert abs(rc.sum() - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# inverse_volatility
# ---------------------------------------------------------------------------

class TestInverseVolatility:
    def test_weights_sum_to_one(self) -> None:
        cov = random_cov()
        w = inverse_volatility(cov)
        assert abs(w.sum() - 1.0) < 1e-8

    def test_weights_non_negative(self) -> None:
        cov = random_cov()
        w = inverse_volatility(cov)
        assert (w >= 0).all()

    def test_lower_vol_higher_weight(self) -> None:
        """Lower-volatility asset should receive proportionally higher weight."""
        cov = diagonal_cov()
        w = inverse_volatility(cov)
        vols = pd.Series(
            [np.sqrt(cov.loc[t, t]) for t in TICKERS], index=TICKERS
        )
        # Asset with lowest vol should have highest weight
        assert w.idxmax() == vols.idxmin(), (
            f"Highest weight at {w.idxmax()}, expected lowest vol at {vols.idxmin()}"
        )

    def test_identity_cov_gives_equal_weights(self) -> None:
        """Inverse-vol on identity = equal weights."""
        cov = identity_cov()
        w = inverse_volatility(cov, min_weight=0.0)
        expected = 1.0 / N
        np.testing.assert_allclose(w.values, expected, atol=1e-10)


# ---------------------------------------------------------------------------
# equal_weight
# ---------------------------------------------------------------------------

class TestEqualWeight:
    def test_sum_to_one(self) -> None:
        w = equal_weight(TICKERS)
        np.testing.assert_allclose(w.sum(), 1.0, atol=1e-12)

    def test_all_equal(self) -> None:
        w = equal_weight(TICKERS)
        np.testing.assert_allclose(w.values, 1.0 / N, atol=1e-12)

    def test_index_matches(self) -> None:
        w = equal_weight(TICKERS)
        assert list(w.index) == TICKERS
