"""
Tests that the pipeline cannot see the future.

    python -m pytest -q

These are the checks a reviewer would ask for: correct t -> t+1 alignment,
no feature that changes when future data is added, training sets that end
before every forecast, and a planted-leak test proving the back-test WOULD
catch leakage if it existed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calendar_utils import next_trading_day                      # noqa: E402
from evaluation import diebold_mariano, pesaran_timmermann, summarize  # noqa: E402
from features import AR_FEATURES, ML_FEATURES, build_features   # noqa: E402
from market_models import (ARBIC, SkWrapper, expanding_window_backtest,  # noqa: E402
                           model_factories)
from sentiment import add_abnormal_features, lexicon_score      # noqa: E402


def synthetic_prices(n=1100, seed=1, drift=0.0004, vol=0.02):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2019-01-02", periods=n)
    r = rng.normal(drift, vol, n)
    close = 100 * np.exp(np.cumsum(r))
    high = close * (1 + np.abs(rng.normal(0, 0.01, n)))
    low = close * (1 - np.abs(rng.normal(0, 0.01, n)))
    open_ = close * (1 + rng.normal(0, 0.005, n))
    vol_ = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol_}, index=idx)


@pytest.fixture(scope="module")
def px():
    return synthetic_prices()


def test_target_is_next_day_return(px):
    f = build_features(px)
    t = f.index[100]
    nxt = px.index[px.index.get_loc(t) + 1]
    assert f.loc[t, "target"] == pytest.approx(px.loc[nxt, "close"] / px.loc[t, "close"] - 1)
    assert f.loc[t, "target_date"] == nxt
    assert np.isnan(f["target"].iloc[-1])          # newest row = live forecast origin


def test_features_do_not_change_when_future_data_is_added(px):
    full = build_features(px)
    for cut in (400, 700, 1000):
        trunc = build_features(px.iloc[:cut])
        common = trunc.index
        pd.testing.assert_frame_equal(trunc[ML_FEATURES + AR_FEATURES],
                                      full.loc[common, ML_FEATURES + AR_FEATURES])


def test_training_always_ends_before_forecast(px):
    f = build_features(px)
    seen = []

    class Spy:
        columns = ["ret_0"]
        def fit(self, X, y):
            self.last = X.index.max(); return self
        def predict(self, X):
            seen.append((self.last, X.index.min())); return np.zeros(len(X))

    expanding_window_backtest(f, {"Spy": Spy}, min_train=300, refit_every=50)
    assert seen and all(last < first for last, first in seen)


def test_planted_leak_is_detected_and_clean_model_is_not_magic(px):
    """If a feature secretly contains r(t+1), the back-test must light up.
    On a pure random walk, the honest pipeline must NOT show skill."""
    f = build_features(px)
    leaky = f.copy()
    leaky["ret_0"] = leaky["target"]                 # deliberately leak tomorrow's return
    mk = lambda: SkWrapper(__import__("sklearn.linear_model", fromlist=["LinearRegression"])
                           .LinearRegression(), columns=["ret_0"])
    bt_leak = expanding_window_backtest(leaky, {"L": mk}, min_train=500, refit_every=50)
    bt_clean = expanding_window_backtest(f, {"L": mk, "RF": model_factories(fast=True)["RandomForest"]},
                                         min_train=500, refit_every=50)
    acc = lambda bt, m: np.mean(np.sign(bt[f"pred_{m}"]) == np.sign(bt["actual_ret"]))
    assert acc(bt_leak, "L") > 0.95
    assert acc(bt_clean, "L") < 0.60 and acc(bt_clean, "RF") < 0.60


def test_ar_bic_recovers_true_order():
    rng = np.random.default_rng(3)
    n = 3000
    r = np.zeros(n)
    e = rng.normal(0, 0.01, n)
    for t in range(2, n):
        r[t] = 0.3 * r[t - 1] - 0.2 * r[t - 2] + e[t]
    close = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range("2010-01-04", periods=n)
    p = pd.DataFrame({"open": close, "high": close * 1.01, "low": close * 0.99,
                      "close": close, "volume": 1e6}, index=idx)
    f = build_features(p).dropna(subset=["target"])
    m = ARBIC().fit(f, f["target"].to_numpy())
    assert m.p_ == 2


def test_nyse_holidays():
    assert next_trading_day("2026-07-02") == pd.Timestamp("2026-07-06")   # Jul 3 observed holiday
    assert next_trading_day("2026-12-24") == pd.Timestamp("2026-12-28")   # Christmas Friday
    assert next_trading_day("2026-11-25") == pd.Timestamp("2026-11-27")   # Thanksgiving
    assert next_trading_day("2026-04-02") == pd.Timestamp("2026-04-06")   # Good Friday
    assert next_trading_day("2026-12-18") == pd.Timestamp("2026-12-21")   # weekend


def test_sentiment_zscore_uses_only_prior_days():
    h = pd.DataFrame({"tone_mean": np.r_[np.zeros(30), 5.0], "log_attention": np.ones(31)},
                     index=pd.bdate_range("2026-01-01", periods=31))
    h.iloc[:30, 0] = np.random.default_rng(0).normal(0, 0.1, 30)
    z = add_abnormal_features(h)["tone_z"]
    # day 31's spike must not affect earlier z-scores
    z2 = add_abnormal_features(h.iloc[:30])["tone_z"]
    pd.testing.assert_series_equal(z.iloc[:30], z2)
    assert z.iloc[-1] > 10


def test_lexicon_negation():
    assert lexicon_score("Nvidia beats estimates") > 0
    assert lexicon_score("Netflix did not beat estimates") < 0
    assert lexicon_score("Amazon shares plunge on weak guidance") < 0


def test_stats_sanity():
    rng = np.random.default_rng(5)
    a = rng.normal(0, 0.02, 2000)
    good = a + rng.normal(0, 0.005, 2000)
    dm, p = diebold_mariano(good - a, -a)
    assert dm < 0 and p < 0.001
    _, pt_p = pesaran_timmermann(a, good)
    assert pt_p < 0.001
    s = summarize(a, rng.normal(0, 0.001, 2000))
    assert 40 < s["dir_acc_pct"] < 60 and s["p_dir_vs_majority"] > 0.01
