"""
Leak-free feature engineering.

THE CORE FIX. In v1, each row t held features that already contained day t's
return (rolling means/volatility, RSI, MA distance, high-low range, volume
change), and the model was trained to predict the SAME day's return
(`train["return"]`). That is contemporaneous leakage: the model learned to
reconstruct today's return from statistics computed with today's return,
which inflates back-test accuracy. At prediction time it then produced an
estimate of today's (already known) return, not tomorrow's.

The convention used everywhere now:

    row t  = information available at the 4pm close of trading day t
    target = r(t+1) = Close(t+1) / Close(t) - 1     (the NEXT session's return)

Every feature is a trailing statistic that only uses data up to and
including day t. `tests/test_leakage.py` checks this by recomputing features
on truncated histories and confirming nothing changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

AR_MAX_LAG = 10   # AR models choose p <= 10 by BIC on the training window

ML_FEATURES = [
    # momentum / reversal
    "ret_0", "ret_lag1", "ret_lag2", "ret_lag3", "ret_lag4",
    "mom_5", "mom_20",
    # volatility regime
    "vol_5", "vol_20", "vol_60", "vol_ratio_5_60", "hl_range", "gap",
    # trend / oscillators
    "ma_dist_5", "ma_dist_20", "ma_dist_50", "rsi_14",
    # liquidity / attention
    "volume_z_20",
    # market context (Nasdaq-100 proxy)
    "mkt_ret_0", "mkt_vol_20", "rel_ret_0",
]
AR_FEATURES = ["ret_0"] + [f"ret_lag{k}" for k in range(1, AR_MAX_LAG)]


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder RSI, scaled to [0, 1]."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = gain / loss.replace(0, np.nan)
    return 1 - 1 / (1 + rs)


def build_features(px: pd.DataFrame, mkt: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    px  : daily OHLCV for one stock (index = trading dates)
    mkt : daily OHLCV for the market proxy, optional

    Returns one row per trading day t with features known at close t,
    `target` = r(t+1) (NaN on the last row) and `target_date` = date t+1.
    """
    c, h, l, o, v = px["close"], px["high"], px["low"], px["open"], px["volume"]
    r = c.pct_change()
    f = pd.DataFrame(index=px.index)

    f["ret_0"] = r                                   # today's return r(t): known at close t
    for k in range(1, AR_MAX_LAG):
        f[f"ret_lag{k}"] = r.shift(k)
    f["mom_5"] = c / c.shift(5) - 1
    f["mom_20"] = c / c.shift(20) - 1

    f["vol_5"] = r.rolling(5).std()
    f["vol_20"] = r.rolling(20).std()
    f["vol_60"] = r.rolling(60).std()
    f["vol_ratio_5_60"] = f["vol_5"] / f["vol_60"]
    f["hl_range"] = (h - l) / c
    f["gap"] = o / c.shift(1) - 1                    # overnight gap into day t

    for w in (5, 20, 50):
        ma = c.rolling(w).mean()
        f[f"ma_dist_{w}"] = (c - ma) / ma
    f["rsi_14"] = _rsi(c)

    lv = np.log(v.replace(0, np.nan))
    lv_mu, lv_sd = lv.rolling(20).mean(), lv.rolling(20).std()
    f["volume_z_20"] = (lv - lv_mu) / lv_sd.replace(0, np.nan)
    f.loc[lv_mu.notna() & f["volume_z_20"].isna(), "volume_z_20"] = 0.0   # flat volume window

    if mkt is not None and len(mkt):
        mr = mkt["close"].pct_change().reindex(px.index)
        f["mkt_ret_0"] = mr
        f["mkt_vol_20"] = mr.rolling(20).std()
        f["rel_ret_0"] = r - mr
    else:
        f["mkt_ret_0"] = 0.0
        f["mkt_vol_20"] = 0.0
        f["rel_ret_0"] = r

    f["close"] = c
    # ---- target: NEXT session's return. The only place shift(-1) is allowed. ----
    f["target"] = c.shift(-1) / c - 1
    f["target_date"] = pd.Series(px.index, index=px.index).shift(-1)

    f = f.replace([np.inf, -np.inf], np.nan)
    return f.dropna(subset=ML_FEATURES + AR_FEATURES)
