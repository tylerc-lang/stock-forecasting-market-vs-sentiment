"""
Daily live forecast for NVDA, NFLX and AMZN — market models AND sentiment
models in one run, written to one tracker per firm.

    python run_daily.py                 # all three firms
    python run_daily.py --tickers NVDA  # one firm
    python run_daily.py --finbert       # add FinBERT to the sentiment scorers

Run it after the 4:00pm ET close (1:00pm PT). Running at night or the next
morning is also fine: the forecast origin is always the LAST COMPLETED
session, and the target is always the next NYSE session after it.

Fixes vs v1:
  * target_date = next trading day after the date of the last close used
    (v1 used next weekday after the run date, so a 12:30am run predicted two
    sessions ahead while being scored as if it were one; holidays ignored)
  * rows are keyed by origin_date, so a weekend or double run can't create a
    second forecast for the same close
  * actuals are filled in return space from one consistently adjusted price
    series (dividend/split adjustments can't create fake errors)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json

import numpy as np
import pandas as pd

import news as newsmod
from calendar_utils import next_trading_day
from config import FIRMS, MARKET_PROXY, RESULTS_DIR, TRACKER_DIR
from features import build_features
from market_models import (CONFORMAL_WINDOW, expanding_window_backtest, forecast_latest,
                           model_factories)
from prices import fetch_prices
from sentiment import daily_features, sentiment_forecast

MARKET_MODELS = ["Naive", "HistMean", "AR", "Ridge", "RandomForest", "GradientBoost"]
SENT_FEATURES = ["n_articles", "n_sources", "tone_mean", "tone_std", "frac_pos", "frac_neg",
                 "net_pos", "news_tone", "social_tone", "log_attention", "reddit_engagement"]


def tracker_path(ticker):
    return TRACKER_DIR / f"{ticker}_daily.csv"


def load_tracker(ticker) -> pd.DataFrame:
    p = tracker_path(ticker)
    if p.exists():
        return pd.read_csv(p, parse_dates=["origin_date", "target_date"])
    return pd.DataFrame()


def fill_actuals(tr: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    if tr.empty:
        return tr
    close = px["close"]
    for i, row in tr.iterrows():
        o, t = pd.Timestamp(row["origin_date"]), pd.Timestamp(row["target_date"])
        if o in close.index and t in close.index:
            tr.at[i, "actual_ret"] = close[t] / close[o] - 1
            tr.at[i, "actual_close"] = close[t]
            tr.at[i, "close"] = close[o]          # refresh with current adjustment basis
    return tr


def market_intervals_source(ticker, feat, factories):
    """Use the saved full back-test for conformal intervals if present, else a quick recent one."""
    p = RESULTS_DIR / f"backtest_{ticker}.csv"
    if p.exists():
        return pd.read_csv(p, parse_dates=["origin_date"])
    n_lab = int(feat["target"].notna().sum())
    start = max(n_lab - CONFORMAL_WINDOW, 300)
    return expanding_window_backtest(feat, factories, min_train=300, start_pos=start)


def run_ticker(ticker: str, mkt: pd.DataFrame | None, args) -> None:
    cfg = FIRMS[ticker]
    print(f"\n══ {ticker} ({cfg['name']}) ══════════════════════════════════")
    px = fetch_prices(ticker, offline=args.offline)
    feat = build_features(px, mkt)
    origin = feat.index[-1]
    target = next_trading_day(origin)
    print(f"  Last completed close: {origin.date()} (${px['close'].iloc[-1]:.2f}) → forecasting {target.date()}")

    tr = fill_actuals(load_tracker(ticker), px)
    if not tr.empty and (tr["origin_date"] == origin).any():
        print(f"  ℹ️  Forecast for origin {origin.date()} already logged — only actuals refreshed.")
        tr.to_csv(tracker_path(ticker), index=False)
        return

    # ── market models ──
    factories = model_factories(fast=args.fast)
    bt = market_intervals_source(ticker, feat, factories)
    mres = forecast_latest(feat, factories, bt)

    row = {"origin_date": origin, "target_date": target,
           "run_timestamp": dt.datetime.now().isoformat(timespec="seconds"),
           "close": float(px["close"].iloc[-1]), "actual_ret": np.nan, "actual_close": np.nan,
           "vol20": float(feat["vol_20"].iloc[-1])}
    for name in MARKET_MODELS:
        row[f"pred_{name}"] = mres[name]["pred_ret"]
        row[f"hw_{name}"] = mres[name]["halfwidth"]
    row["ar_lag"] = mres["AR"]["ar_lag"]

    # ── news + sentiment ──
    if args.no_news:
        sel, stats = [], {"skipped": True}
    else:
        print("  Fetching news …")
        arts, _counts = newsmod.gather_news(ticker, cfg)
        sel, stats = newsmod.select_for_origin(arts, cfg, origin)
        newsmod.archive(ticker, origin, sel)
    sf = daily_features(sel, use_finbert=args.finbert)
    row.update(sf)
    row["news_filter_stats"] = json.dumps(stats)

    hist_cols = SENT_FEATURES + ["actual_ret"]
    hist = (tr.set_index("origin_date")[hist_cols] if not tr.empty and "tone_mean" in tr
            else pd.DataFrame(columns=hist_cols))
    today = pd.DataFrame([{**{k: sf[k] for k in SENT_FEATURES}, "actual_ret": np.nan}], index=[origin])
    hist = pd.concat([hist.astype(float), today.astype(float)])
    sres = sentiment_forecast(hist, row["vol20"])
    row["tone_z"] = sres["tone_z"]
    row["sent_rule_mode"] = sres["rule_mode"]
    row["pred_SentimentRule"] = sres["rule_pred_ret"]
    row["pred_SentimentFit"] = sres["fit_pred_ret"]
    row["sent_fit_n_train"] = sres["fit_n_train"]

    tr = pd.concat([tr, pd.DataFrame([row])], ignore_index=True)
    tr.to_csv(tracker_path(ticker), index=False)
    print_report(ticker, row, stats, tr)


def print_report(ticker, row, stats, tr):
    c = row["close"]
    print(f"\n  {'Model':<16}{'Pred ret':>10}{'Pred close':>12}{'80% interval':>24}")
    for name in MARKET_MODELS + ["SentimentRule", "SentimentFit"]:
        r = row.get(f"pred_{name}")
        if r is None or pd.isna(r):
            continue
        hw = row.get(f"hw_{name}", np.nan)
        iv = (f"${c*(1+r-hw):,.2f} – ${c*(1+r+hw):,.2f}" if pd.notna(hw) else "")
        print(f"  {name:<16}{r*100:>9.3f}%{c*(1+r):>12,.2f}{iv:>24}")
    print(f"\n  News: {stats}")
    print(f"  Tone (mean): {row.get('tone_mean', np.nan):+.3f}   abnormal tone z: "
          f"{row.get('tone_z', np.nan):+.2f}   mode: {row['sent_rule_mode']}")
    done = tr.dropna(subset=["actual_ret"])
    if len(done):
        print(f"\n  Live record so far ({len(done)} realised days) — directional hit rate:")
        for name in ["AR", "Ridge", "RandomForest", "GradientBoost", "SentimentRule", "SentimentFit"]:
            col = f"pred_{name}"
            if col in done:
                d = done.dropna(subset=[col])
                d = d[(d[col] != 0) & (d["actual_ret"] != 0)]
                if len(d):
                    acc = np.mean(np.sign(d[col]) == np.sign(d["actual_ret"]))
                    print(f"    {name:<16}{acc:>7.1%}  (n={len(d)})")


def notify(msg: str):
    import subprocess
    try:
        subprocess.run(["osascript", "-e", f'display notification "{msg}" with title "Stock forecasts"'],
                       capture_output=True, timeout=5)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=list(FIRMS))
    ap.add_argument("--offline", action="store_true", help="use cached prices only")
    ap.add_argument("--no-news", action="store_true", help="skip news fetching (testing)")
    ap.add_argument("--finbert", action="store_true")
    ap.add_argument("--fast", action="store_true")
    args = ap.parse_args()

    try:
        mkt = fetch_prices(MARKET_PROXY, offline=args.offline)
    except Exception as e:
        print(f"⚠️  Market proxy {MARKET_PROXY} unavailable ({e}); market features set to 0.")
        mkt = None
    for t in args.tickers:
        run_ticker(t.upper(), mkt, args)
    notify(f"Forecasts logged for {', '.join(args.tickers)}")


if __name__ == "__main__":
    main()
