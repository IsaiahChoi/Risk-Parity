"""
data_loader.py
==============
Functions for fetching and aligning price and macro data.

Dependencies
------------
- yfinance  : asset price download
- fredapi   : FRED macro series download
- pandas    : data manipulation
"""

from __future__ import annotations

import logging
from typing import List, Optional

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Price data
# ---------------------------------------------------------------------------

def fetch_prices(
    tickers: List[str],
    start: str,
    end: str,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """Download daily adjusted-close prices for a list of tickers.

    Args:
        tickers: List of Yahoo Finance ticker symbols.
        start: Start date string, e.g. "2007-01-01".
        end: End date string, e.g. "2024-12-31".
        auto_adjust: If True, use split/dividend-adjusted prices (default).

    Returns:
        DataFrame with DatetimeIndex (business days), columns = tickers.
        Rows with all NaN are dropped; remaining NaNs are forward-filled
        then back-filled to handle sporadic missing values.

    Raises:
        ValueError: If no data could be fetched for any ticker.
    """
    logger.info("Fetching prices for %d tickers: %s", len(tickers), tickers)

    raw: pd.DataFrame = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=False,
        threads=True,
    )

    # yfinance returns multi-level columns when >1 ticker
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:
        # Single ticker – column is the price series
        prices = raw[["Close"]]
        prices.columns = tickers

    # Ensure column order matches input tickers (fill missing tickers with NaN)
    prices = prices.reindex(columns=tickers)

    if prices.empty:
        raise ValueError(
            f"No price data returned for tickers {tickers} "
            f"between {start} and {end}."
        )

    # Drop rows where ALL assets are NaN (e.g. market holidays across all)
    prices = prices.dropna(how="all")

    # Forward-fill then back-fill sporadic gaps (e.g. different exchange holidays)
    prices = prices.ffill().bfill()

    logger.info(
        "Prices fetched: %d rows x %d cols, range %s to %s",
        len(prices),
        len(prices.columns),
        prices.index[0].date(),
        prices.index[-1].date(),
    )
    return prices


def prices_to_monthly(prices: pd.DataFrame) -> pd.DataFrame:
    """Resample daily prices to month-end frequency.

    Args:
        prices: Daily price DataFrame.

    Returns:
        Month-end price DataFrame (last available price each month).
    """
    return prices.resample("ME").last()


def prices_to_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute daily simple returns from a price DataFrame.

    Args:
        prices: Price DataFrame (any frequency).

    Returns:
        Return DataFrame of the same shape (first row is NaN and dropped).
    """
    return prices.pct_change().dropna(how="all")


def monthly_returns_from_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute month-end-to-month-end simple returns.

    Args:
        prices: Daily price DataFrame.

    Returns:
        Monthly return DataFrame.
    """
    monthly = prices_to_monthly(prices)
    return monthly.pct_change().dropna(how="all")


# ---------------------------------------------------------------------------
# FRED macro data
# ---------------------------------------------------------------------------

def fetch_fred_series(
    series_ids: List[str],
    start: str,
    end: str,
    api_key: Optional[str] = None,
) -> pd.DataFrame:
    """Download one or more FRED series and return as a monthly DataFrame.

    Args:
        series_ids: List of FRED series identifiers, e.g. ["INDPRO", "CPIAUCSL"].
        start: Start date string, e.g. "2000-01-01".
        end: End date string, e.g. "2024-12-31".
        api_key: FRED API key. If None, attempts to read from the
            ``FRED_API_KEY`` environment variable via ``config.FRED_API_KEY``.

    Returns:
        DataFrame with monthly DatetimeIndex (month-end), columns = series_ids.
        Values are the last reported observation for each month.

    Raises:
        ImportError: If ``fredapi`` is not installed.
        ValueError: If ``api_key`` is empty/None and not set in environment.
    """
    try:
        from fredapi import Fred  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "fredapi is required: pip install fredapi"
        ) from exc

    if not api_key:
        from config import FRED_API_KEY as _env_key  # noqa: PLC0415
        api_key = _env_key

    if not api_key:
        raise ValueError(
            "A FRED API key is required. Set the FRED_API_KEY environment "
            "variable or obtain a free key at "
            "https://fred.stlouisfed.org/docs/api/api_key.html"
        )

    fred = Fred(api_key=api_key)

    series_list = []
    for sid in series_ids:
        logger.info("Fetching FRED series: %s", sid)
        s: pd.Series = fred.get_series(
            sid,
            observation_start=start,
            observation_end=end,
        )
        s.name = sid
        series_list.append(s)

    df = pd.concat(series_list, axis=1)

    # Ensure DatetimeIndex and resample to month-end
    df.index = pd.DatetimeIndex(df.index)
    df = df.resample("ME").last()

    # Forward-fill any internal gaps (some series revise with a short lag)
    df = df.ffill()

    logger.info(
        "FRED data fetched: %d months x %d series, range %s to %s",
        len(df),
        len(df.columns),
        df.index[0].date(),
        df.index[-1].date(),
    )
    return df


# ---------------------------------------------------------------------------
# Alignment helpers
# ---------------------------------------------------------------------------

def align_to_common_index(
    *dfs: pd.DataFrame,
    method: str = "inner",
) -> tuple[pd.DataFrame, ...]:
    """Align multiple DataFrames to a common DatetimeIndex.

    Args:
        *dfs: DataFrames to align.
        method: "inner" (intersection) or "outer" (union, NaNs filled).

    Returns:
        Tuple of aligned DataFrames.
    """
    if not dfs:
        return ()

    common = dfs[0].index
    for df in dfs[1:]:
        if method == "inner":
            common = common.intersection(df.index)
        else:
            common = common.union(df.index)

    return tuple(df.reindex(common) for df in dfs)


def load_all_data(
    tickers: List[str],
    fred_series_ids: List[str],
    start: str,
    end: str,
    fred_api_key: Optional[str] = None,
) -> dict:
    """Convenience loader that fetches and returns all project data.

    Args:
        tickers: Asset ticker list.
        fred_series_ids: FRED series IDs.
        start: Start date.
        end: End date.
        fred_api_key: Optional FRED API key.

    Returns:
        Dict with keys:
            "prices_daily"   : pd.DataFrame – daily adjusted closes.
            "prices_monthly" : pd.DataFrame – month-end prices.
            "returns_daily"  : pd.DataFrame – daily simple returns.
            "returns_monthly": pd.DataFrame – monthly simple returns.
            "macro_monthly"  : pd.DataFrame – FRED series at month-end.
    """
    prices_daily = fetch_prices(tickers, start=start, end=end)
    prices_monthly = prices_to_monthly(prices_daily)
    returns_daily = prices_to_returns(prices_daily)
    returns_monthly = monthly_returns_from_prices(prices_daily)
    macro_monthly = fetch_fred_series(
        fred_series_ids,
        start=start,
        end=end,
        api_key=fred_api_key,
    )

    return {
        "prices_daily": prices_daily,
        "prices_monthly": prices_monthly,
        "returns_daily": returns_daily,
        "returns_monthly": returns_monthly,
        "macro_monthly": macro_monthly,
    }
