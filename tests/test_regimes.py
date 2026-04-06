"""
tests/test_regimes.py
=====================
Unit tests for macro_regimes.py.

Run with:
    pytest tests/test_regimes.py -v
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pandas as pd
import pytest

from src.macro_regimes import (
    REGIME_LABELS,
    add_regime_lag,
    classify_regime,
    compute_yoy_change,
    regime_summary,
    build_regimes,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_monthly_series(
    values: list[float],
    start: str = "2000-01-31",
) -> pd.Series:
    """Build a monthly pd.Series from a list of values."""
    idx = pd.date_range(start=start, periods=len(values), freq="ME")
    return pd.Series(values, index=idx, dtype=float)


@pytest.fixture
def flat_series() -> pd.Series:
    """100 months of constant value = 100. YoY change = 0%."""
    return make_monthly_series([100.0] * 100)


@pytest.fixture
def growing_series() -> pd.Series:
    """Monthly level growing at 5% YoY (~0.407% per month)."""
    monthly_rate = (1.05) ** (1 / 12) - 1
    levels = [100.0 * (1 + monthly_rate) ** i for i in range(120)]
    return make_monthly_series(levels)


@pytest.fixture
def synthetic_macro() -> tuple[pd.Series, pd.Series]:
    """
    Construct synthetic INDPRO and CPI series whose regimes are known exactly.

    Layout (each block = 20 months, total = 80 months + 60 warm-up = 140 months):
    - Months  0-59 : warm-up (values at median → ambiguous, warm-up for median)
    - Months 60-79 : high growth (5%), low inflation (1%)  → Goldilocks
    - Months 80-99 : high growth (5%), high inflation (4%) → Reflation
    - Months 100-119: low growth (-1%), high inflation (4%) → Stagflation
    - Months 120-139: low growth (-1%), low inflation (1%) → Deflation
    """
    n_warmup = 60
    n_block = 20

    # Build month-by-month YoY values directly
    # During warm-up: 0% growth, 2% inflation (will be used as median)
    warmup_growth = [0.0] * n_warmup
    warmup_infl = [2.0] * n_warmup

    goldilocks_growth = [8.0] * n_block
    goldilocks_infl = [0.5] * n_block

    reflation_growth = [8.0] * n_block
    reflation_infl = [5.0] * n_block

    stagflation_growth = [-4.0] * n_block
    stagflation_infl = [5.0] * n_block

    deflation_growth = [-4.0] * n_block
    deflation_infl = [0.5] * n_block

    growth_vals = (
        warmup_growth + goldilocks_growth + reflation_growth
        + stagflation_growth + deflation_growth
    )
    infl_vals = (
        warmup_infl + goldilocks_infl + reflation_infl
        + stagflation_infl + deflation_infl
    )

    idx = pd.date_range("2000-01-31", periods=len(growth_vals), freq="ME")
    indpro_yoy = pd.Series(growth_vals, index=idx, name="INDPRO_YoY")
    cpi_yoy = pd.Series(infl_vals, index=idx, name="CPI_YoY")

    return indpro_yoy, cpi_yoy


# ---------------------------------------------------------------------------
# compute_yoy_change
# ---------------------------------------------------------------------------

class TestComputeYoYChange:
    def test_flat_series_returns_zero(self, flat_series: pd.Series) -> None:
        """Flat series should have YoY change ≈ 0%."""
        yoy = compute_yoy_change(flat_series)
        # First 12 entries are NaN
        assert yoy.iloc[:12].isna().all()
        np.testing.assert_allclose(yoy.iloc[12:].values, 0.0, atol=1e-10)

    def test_growing_series_constant_yoy(self, growing_series: pd.Series) -> None:
        """Series growing at 5% YoY should have YoY ≈ 5% after warm-up."""
        yoy = compute_yoy_change(growing_series)
        valid = yoy.dropna()
        np.testing.assert_allclose(valid.values, 5.0, atol=0.01)

    def test_output_length(self, flat_series: pd.Series) -> None:
        """Output length equals input length."""
        yoy = compute_yoy_change(flat_series)
        assert len(yoy) == len(flat_series)

    def test_name_preserved(self) -> None:
        """Series name is reflected in the output name."""
        s = make_monthly_series([100.0] * 24, start="2010-01-31")
        s.name = "TEST"
        yoy = compute_yoy_change(s)
        assert "TEST" in yoy.name


# ---------------------------------------------------------------------------
# classify_regime
# ---------------------------------------------------------------------------

class TestClassifyRegime:
    def test_regime_in_canonical_set(self, synthetic_macro: tuple) -> None:
        """Every non-NaN regime label must be one of the four canonical values."""
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        valid = regimes.dropna()
        assert set(valid.unique()).issubset(set(REGIME_LABELS)), (
            f"Unexpected regime labels: {set(valid.unique()) - set(REGIME_LABELS)}"
        )

    def test_warmup_returns_nan(self, synthetic_macro: tuple) -> None:
        """First (lookback_months - 1) entries should be NaN."""
        indpro_yoy, cpi_yoy = synthetic_macro
        lookback = 60
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=lookback)
        nan_count = regimes.iloc[: lookback - 1].isna().sum()
        assert nan_count == lookback - 1, (
            f"Expected {lookback - 1} NaN values, got {nan_count}"
        )

    def test_goldilocks_block(self, synthetic_macro: tuple) -> None:
        """Months 60-79 in synthetic data should classify as Goldilocks."""
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        # Block starts at index 60 (after 60-month warm-up → first valid regime)
        block = regimes.iloc[60:80].dropna()
        assert (block == "Goldilocks").all(), (
            f"Expected all Goldilocks, got: {block.value_counts().to_dict()}"
        )

    def test_stagflation_block(self, synthetic_macro: tuple) -> None:
        """Months 100-119 in synthetic data should classify as Stagflation."""
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        block = regimes.iloc[100:120].dropna()
        assert (block == "Stagflation").all(), (
            f"Expected all Stagflation, got: {block.value_counts().to_dict()}"
        )

    def test_deflation_block(self, synthetic_macro: tuple) -> None:
        """First months of the deflation block should classify as Deflation.

        Note: The rolling median window naturally shifts as low-growth data
        accumulates. Once the window is dominated by -4% values, -4% becomes
        the new median, making current >= median (Goldilocks). We check only
        the first 10 months of the 20-month block, which are clearly Deflation.
        """
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        # First 10 months of the deflation block (indices 120-129) are unambiguous
        block = regimes.iloc[120:130].dropna()
        assert (block == "Deflation").all(), (
            f"Expected all Deflation in first half, got: {block.value_counts().to_dict()}"
        )

    def test_reflation_block(self, synthetic_macro: tuple) -> None:
        """Months 80-99 in synthetic data should classify as Reflation."""
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        block = regimes.iloc[80:100].dropna()
        assert (block == "Reflation").all(), (
            f"Expected all Reflation, got: {block.value_counts().to_dict()}"
        )

    def test_output_index_matches_input(self, synthetic_macro: tuple) -> None:
        """Output index should match the input index."""
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy)
        assert regimes.index.equals(indpro_yoy.index)

    def test_different_lookbacks_change_result(self, synthetic_macro: tuple) -> None:
        """Different lookback windows should yield different regime counts."""
        indpro_yoy, cpi_yoy = synthetic_macro
        r36 = classify_regime(indpro_yoy, cpi_yoy, lookback_months=36)
        r60 = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        # Warm-up NaN counts differ
        assert r36.isna().sum() != r60.isna().sum()


# ---------------------------------------------------------------------------
# add_regime_lag
# ---------------------------------------------------------------------------

class TestAddRegimeLag:
    def test_lag_shifts_values(self, synthetic_macro: tuple) -> None:
        """Lagged series at position T+1 should equal unlagged at T."""
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        lagged = add_regime_lag(regimes, lag_months=1)

        # For each valid position T, lagged[T+1] should equal regimes[T]
        valid_idx = regimes.dropna().index
        for t in valid_idx[:-1]:
            t_idx = regimes.index.get_loc(t)
            t1 = regimes.index[t_idx + 1]
            assert regimes.loc[t] == lagged.loc[t1], (
                f"Lag mismatch at {t}: regimes={regimes.loc[t]}, lagged[T+1]={lagged.loc[t1]}"
            )

    def test_lag_introduces_nan_at_start(self, synthetic_macro: tuple) -> None:
        """With lag=1, the first observation should be NaN (or the warm-up NaN extends)."""
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        lagged = add_regime_lag(regimes, lag_months=1)
        # The lagged series should have at least one more NaN than the original
        assert lagged.isna().sum() >= regimes.isna().sum()

    def test_lag_zero_is_identity(self, synthetic_macro: tuple) -> None:
        """Lag of 0 should return the same series values."""
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy)
        lagged_0 = add_regime_lag(regimes, lag_months=0)
        # Values should be identical
        pd.testing.assert_series_equal(
            regimes.dropna(), lagged_0.dropna(), check_names=False
        )

    def test_no_lookahead_property(self, synthetic_macro: tuple) -> None:
        """
        The regime at month T (after lag) must not use information from
        month T itself. Concretely: if we know the classification at the
        end of warm-up month 59 (index 59), it should appear as the regime
        label at index 60 in the lagged series.
        """
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        lagged = add_regime_lag(regimes, lag_months=1)

        # Find first non-NaN in the raw series
        first_valid_pos = regimes.first_valid_index()
        raw_label_at_first_valid = regimes.loc[first_valid_pos]

        # In lagged series, the same label should appear one step later
        first_valid_pos_idx = regimes.index.get_loc(first_valid_pos)
        if first_valid_pos_idx + 1 < len(lagged):
            next_date = regimes.index[first_valid_pos_idx + 1]
            assert lagged.loc[next_date] == raw_label_at_first_valid, (
                "Lagged regime does not correctly defer the regime by one month."
            )


# ---------------------------------------------------------------------------
# regime_summary
# ---------------------------------------------------------------------------

class TestRegimeSummary:
    def test_fractions_sum_to_100(self, synthetic_macro: tuple) -> None:
        """Fraction column should sum to ~100%."""
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        summary = regime_summary(regimes)
        total = summary["Fraction (%)"].sum()
        assert abs(total - 100.0) < 0.5, f"Fractions sum to {total:.2f}%, expected 100%."  # rounding to 1dp

    def test_months_match_non_nan_count(self, synthetic_macro: tuple) -> None:
        """Total months in summary should equal number of non-NaN regime labels."""
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        summary = regime_summary(regimes)
        assert summary["Months"].sum() == regimes.notna().sum()

    def test_all_four_regimes_present(self, synthetic_macro: tuple) -> None:
        """All four canonical regimes should appear in the summary."""
        indpro_yoy, cpi_yoy = synthetic_macro
        regimes = classify_regime(indpro_yoy, cpi_yoy, lookback_months=60)
        summary = regime_summary(regimes)
        assert set(summary["Regime"].values) == set(REGIME_LABELS)


# ---------------------------------------------------------------------------
# build_regimes (integration)
# ---------------------------------------------------------------------------

class TestBuildRegimes:
    def test_returns_all_keys(self, synthetic_macro: tuple) -> None:
        """build_regimes should return a dict with all expected keys."""
        indpro_yoy, cpi_yoy = synthetic_macro
        # Build a fake macro_df
        idx = indpro_yoy.index

        # We need INDPRO levels to derive YoY; use cumulative product as proxy
        # For simplicity, pass the YoY series directly by constructing level series
        # INDPRO: start at 100, grow by yoy% annually
        # Actually build_regimes takes a macro_df with INDPRO and CPIAUCSL columns
        # Build levels from YoY values using reverse engineering
        indpro_levels = _yoy_to_levels(indpro_yoy)
        cpi_levels = _yoy_to_levels(cpi_yoy)

        macro_df = pd.DataFrame(
            {"INDPRO": indpro_levels, "CPIAUCSL": cpi_levels}, index=idx
        )
        result = build_regimes(macro_df, lookback_months=60, lag_months=1)

        expected_keys = {
            "indpro_yoy", "cpi_yoy", "regime_raw", "regime_lagged", "regime_summary"
        }
        assert expected_keys.issubset(result.keys())

    def test_lagged_has_more_nans(self, synthetic_macro: tuple) -> None:
        """Lagged regime series should have at least as many NaNs as raw."""
        indpro_yoy, cpi_yoy = synthetic_macro
        indpro_levels = _yoy_to_levels(indpro_yoy)
        cpi_levels = _yoy_to_levels(cpi_yoy)
        idx = indpro_yoy.index
        macro_df = pd.DataFrame(
            {"INDPRO": indpro_levels, "CPIAUCSL": cpi_levels}, index=idx
        )
        result = build_regimes(macro_df, lookback_months=60, lag_months=1)
        assert result["regime_lagged"].isna().sum() >= result["regime_raw"].isna().sum()


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _yoy_to_levels(yoy: pd.Series) -> pd.Series:
    """Approximate monthly level series consistent with given YoY changes.

    Uses the identity: level[t] = level[t-12] * (1 + yoy[t]/100).
    Seed the first 12 months at 100.0.
    """
    n = len(yoy)
    levels = np.full(n, 100.0)
    for i in range(12, n):
        y = yoy.iloc[i]
        if not np.isnan(y):
            levels[i] = levels[i - 12] * (1 + y / 100)
        else:
            levels[i] = levels[i - 1]
    return pd.Series(levels, index=yoy.index)
