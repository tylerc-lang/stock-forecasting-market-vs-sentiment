"""
Historical expanding-window back-test of the market-data models.

    python backtest.py            # all three firms, full settings (~5-10 min)
    python backtest.py --fast     # fewer trees, for a quick check

For each firm this produces, in results/:
  backtest_<T>.csv        every out-of-sample forecast (origin, target, actual, each model)
  metrics_<T>.csv         MAE/RMSE/MAPE, OOS R^2, Diebold-Mariano, directional accuracy
                          with Wilson CI, binomial and Pesaran-Timmermann tests
  importance_<T>.csv      out-of-sample permutation importance (RandomForest, GradientBoost)
  placebo_<T>.csv         same pipeline with shuffled training targets (leakage check)
"""

from __future__ import annotations

import argparse

import pandas as pd

from config import FIRMS, MARKET_PROXY, RESULTS_DIR
from evaluation import evaluation_table
from features import build_features
from market_models import (expanding_window_backtest, model_factories,
                           permutation_importance_oos)
from prices import fetch_prices

MODELS = ["Naive", "HistMean", "AR", "Ridge", "RandomForest", "GradientBoost"]


def run(ticker: str, mkt, fast: bool, offline: bool) -> pd.DataFrame:
    print(f"\n── {ticker} ─────────────────────────────")
    px = fetch_prices(ticker, offline=offline)
    feat = build_features(px, mkt)
    fac = model_factories(fast=fast)
    bt = expanding_window_backtest(feat, fac)
    bt.insert(0, "ticker", ticker)
    bt.to_csv(RESULTS_DIR / f"backtest_{ticker}.csv", index=False)
    print(f"  {len(bt)} out-of-sample days: {bt.origin_date.min().date()} → {bt.origin_date.max().date()}")

    met = evaluation_table(bt, MODELS)
    met.to_csv(RESULTS_DIR / f"metrics_{ticker}.csv")
    show = ["n", "MAE_ret_pct", "RMSE_ret_pct", "OOS_R2_vs_naive_pct", "DM_p_beats_naive",
            "dir_acc_pct", "majority_baseline_pct", "p_dir_vs_majority", "PT_p"]
    print(met[[c for c in show if c in met]].round(3).to_string())

    imp = pd.DataFrame({m: permutation_importance_oos(feat, fac[m]) for m in ("RandomForest", "GradientBoost")})
    imp.round(3).to_csv(RESULTS_DIR / f"importance_{ticker}.csv")

    plac = expanding_window_backtest(feat, {"RandomForest": fac["RandomForest"],
                                            "Ridge": fac["Ridge"]}, placebo=True)
    pm = evaluation_table(plac, ["RandomForest", "Ridge"])
    pm.to_csv(RESULTS_DIR / f"placebo_{ticker}.csv")
    print(f"  Placebo (shuffled targets) dir. accuracy: "
          + ", ".join(f"{m} {pm.loc[m, 'dir_acc_pct']:.1f}%" for m in pm.index)
          + f"  vs majority baseline {pm['majority_baseline_pct'].iloc[0]:.1f}%")
    return bt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=list(FIRMS))
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    try:
        mkt = fetch_prices(MARKET_PROXY, offline=args.offline)
    except Exception as e:
        print(f"⚠️  {MARKET_PROXY} unavailable ({e}); market features set to 0.")
        mkt = None
    for t in args.tickers:
        run(t.upper(), mkt, args.fast, args.offline)
    print("\nDone. Next: python report.py")


if __name__ == "__main__":
    main()
