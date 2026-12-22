"""
Price data loading.

Key fix vs v1: only COMPLETED trading sessions are used. In v1 the
sentiment scripts called yf.download(period="30d"), which returns today's
partial bar when run during market hours, so "last_close" was sometimes an
intraday price. Here today's bar is dropped until the session has closed.
"""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import PRICE_DIR, START_DATE

ET = ZoneInfo("America/New_York")


def _normalize(raw: pd.DataFrame) -> pd.DataFrame:
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0] for c in raw.columns]
    df = raw.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.replace([np.inf, -np.inf], np.nan).dropna()


def drop_incomplete_session(df: pd.DataFrame, now: dt.datetime | None = None) -> pd.DataFrame:
    """Drop today's bar unless the 4pm ET close has passed (20 min buffer for data delays)."""
    now = now or dt.datetime.now(ET)
    if len(df) and df.index[-1].date() >= now.date() and now.time() < dt.time(16, 20):
        return df.iloc[:-1]
    return df


def fetch_prices(ticker: str, start: str = START_DATE, offline: bool = False,
                 adjusted: bool = True) -> pd.DataFrame:
    """Daily OHLCV. Cached to data/prices/<ticker>.csv; offline=True reads the cache only."""
    suffix = "" if adjusted else "_raw"
    path = PRICE_DIR / f"{ticker}{suffix}.csv"
    if offline:
        if not path.exists():
            raise FileNotFoundError(f"No cached prices at {path}. Run once with internet first.")
        return pd.read_csv(path, index_col="date", parse_dates=True)

    import yfinance as yf
    raw = yf.download(ticker, start=start, auto_adjust=adjusted, progress=False, actions=False)
    if raw is None or raw.empty:
        raise ValueError(f"yfinance returned no data for {ticker}")
    df = drop_incomplete_session(_normalize(raw))
    df.to_csv(path)
    return df
