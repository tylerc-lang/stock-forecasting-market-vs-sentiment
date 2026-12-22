"""
Re-align the v1 tracker files so the live Sep-Dec 2026 data you already
collected can still be used.

Put the old files in legacy/ with their original names:
    nvda_tracker.csv  nvda_sentiment_tracker.csv
    nflx_tracker.csv  nflx_sentiment_tracker.csv
    amzn_tracker.csv  amzn_sentiment_tracker.csv
then run:
    python repair_trackers.py

What it fixes, row by row:
  1. Finds the trading day whose actual close equals the stored `last_close`
     (that is the TRUE forecast origin). If no close matches and the run date
     was a trading day, the stored price was an intraday quote; the row is
     kept and flagged `intraday_origin`.
  2. Sets the target to the next NYSE session after that origin (v1 used the
     next weekday after the RUN date, so a late-night run skipped a session,
     and holidays were treated as trading days).
  3. Recomputes the realised return and direction against the correct target.

Output: legacy/<T>_market_realigned.csv, legacy/<T>_sentiment_realigned.csv,
and legacy/realignment_summary.csv (how many rows were mis-aligned and how
much the recorded accuracy changes after the fix).

Important: the v1 MARKET predictions came from the leaky models (see
features.py), so they are realigned only to document the problem. Use the
back-test (backtest.py) for market-model results. The v1 SENTIMENT scores are
genuine day-t information and remain usable as a sentiment signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import FIRMS, LEGACY_DIR
from prices import fetch_prices

TOL = 0.003   # 0.3% match tolerance between stored last_close and an actual close


def locate_origin(run_date: pd.Timestamp, last_close: float, close: pd.Series):
    window = close[(close.index <= run_date) & (close.index >= run_date - pd.Timedelta(days=10))]
    rel = (window - last_close).abs() / last_close
    hits = rel[rel < TOL]
    if len(hits):
        return hits.index.max(), "matched_close"
    if run_date in close.index:
        return run_date, "intraday_origin"
    return None, "unresolved"


def realign(df: pd.DataFrame, close: pd.Series) -> pd.DataFrame:
    df = df.copy()
    df["run_date"] = pd.to_datetime(df["run_date"], format="mixed").dt.normalize()
    df["old_target_date"] = pd.to_datetime(df["target_date"], format="mixed").dt.normalize()
    rows = []
    for _, r in df.iterrows():
        origin, how = locate_origin(r["run_date"], float(r["last_close"]), close)
        if origin is None:
            rows.append({"origin_date": pd.NaT, "target_date": pd.NaT, "origin_method": how}); continue
        later = close.index[close.index > origin]
        tgt = later[0] if len(later) else pd.NaT
        act = close[tgt] / float(r["last_close"]) - 1 if pd.notna(tgt) else np.nan
        rows.append({"origin_date": origin, "target_date": tgt, "origin_method": how,
                     "actual_ret": act, "actual_close_fixed": close.get(tgt, np.nan)})
    fix = pd.DataFrame(rows, index=df.index)
    out = pd.concat([df.drop(columns=["target_date"]), fix], axis=1)
    out["close"] = out["last_close"]
    out["target_was_misaligned"] = out["old_target_date"] != out["target_date"]
    return out[out["origin_date"].notna()].drop_duplicates("origin_date", keep="first")


def _dir_acc(actual, pred):
    m = (pred != 0) & (actual != 0) & pred.notna() & actual.notna()
    return float(np.mean(np.sign(pred[m]) == np.sign(actual[m]))) if m.any() else np.nan


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true", help="use cached prices only")
    args = ap.parse_args()
    summary = []
    for t in FIRMS:
        lo = t.lower()
        try:
            close = fetch_prices(t, adjusted=False, offline=args.offline)["close"]
        except Exception as e:
            print(f"  {t}: download failed ({e}); using cached prices")
            close = fetch_prices(t, adjusted=False, offline=True)["close"]

        mp = LEGACY_DIR / f"{lo}_tracker.csv"
        if mp.exists():
            m = realign(pd.read_csv(mp), close)
            for k, name in (("ar", "AR"), ("rf", "RandomForest"), ("gb", "GradientBoost")):
                m[f"pred_{name}_v1"] = m[f"{k}_pred_close"] / m["last_close"] - 1
            m.to_csv(LEGACY_DIR / f"{t}_market_realigned.csv", index=False)
            done = m.dropna(subset=["actual_ret"])
            for name, k in (("RandomForest", "rf"), ("GradientBoost", "gb"), ("AR", "ar")):
                summary.append({
                    "ticker": t, "file": "market", "model": f"{name} (v1, leaky)",
                    "rows": len(done), "misaligned_targets": int(done["target_was_misaligned"].sum()),
                    "intraday_origins": int((done["origin_method"] == "intraday_origin").sum()),
                    "dir_acc_as_recorded": pd.to_numeric(done.get(f"{k}_dir_correct"), errors="coerce").mean(),
                    "dir_acc_realigned": _dir_acc(done["actual_ret"], done[f"pred_{name}_v1"]),
                })

        sp = LEGACY_DIR / f"{lo}_sentiment_tracker.csv"
        if sp.exists():
            s = realign(pd.read_csv(sp), close)
            s["pred_SentimentV1"] = s["pred_close"] / s["last_close"] - 1
            s["pred_SentimentSign"] = np.sign(s["weighted_sentiment_score"]) * 1e-4
            # abnormal tone: today's score vs the PRIOR 20 runs (expanding until 20)
            ws = s["weighted_sentiment_score"]
            mu = ws.shift(1).rolling(20, min_periods=5).mean()
            sd = ws.shift(1).rolling(20, min_periods=5).std()
            s["sent_z"] = (ws - mu) / sd
            s["pred_SentimentAbnormal"] = np.sign(s["sent_z"]) * 1e-4
            s.to_csv(LEGACY_DIR / f"{t}_sentiment_realigned.csv", index=False)
            done = s.dropna(subset=["actual_ret"])
            for col, label in (("pred_SentimentV1", "Sentiment v1 mapping"),
                               ("pred_SentimentSign", "Sign of weighted score"),
                               ("pred_SentimentAbnormal", "Abnormal tone (z vs prior 20)")):
                summary.append({
                    "ticker": t, "file": "sentiment", "model": label, "rows": len(done),
                    "misaligned_targets": int(done["target_was_misaligned"].sum()),
                    "intraday_origins": int((done["origin_method"] == "intraday_origin").sum()),
                    "dir_acc_as_recorded": (pd.to_numeric(done["actual_dir_correct"], errors="coerce").mean()
                                            if col == "pred_SentimentV1" else np.nan),
                    "dir_acc_realigned": _dir_acc(done["actual_ret"], done[col]),
                })
    if not summary:
        print(f"No legacy files found in {LEGACY_DIR}. Copy the old *_tracker.csv files there first.")
        return
    out = pd.DataFrame(summary)
    out.to_csv(LEGACY_DIR / "realignment_summary.csv", index=False)
    with pd.option_context("display.width", 160):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
