"""
Forecast evaluation and statistical tests.

v1 reported point accuracies (e.g. "90% directional accuracy") on 12 days with
no uncertainty, no benchmark test, and computed direction against a prior
close that was sometimes two sessions old. Every number here is computed in
return space against the correct t -> t+1 target, with:

  * MAE / RMSE (return %-points and $), MAPE on price
  * Out-of-sample R^2 vs the naive random-walk forecast
  * Diebold-Mariano test (Harvey-Leybourne-Newbold small-sample version):
      is the model's squared error significantly lower than naive's?
  * Directional accuracy with a Wilson 95% CI, tested against
      (a) a coin flip (50%) and (b) the "always guess the majority direction"
      base rate — stocks rise on ~52-55% of days, so 52% accuracy is NOT skill
  * Pesaran-Timmermann test: is direction predicted better than chance
      given how often the model and the market each go up?
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return (centre - half, centre + half)


def diebold_mariano(e_model: np.ndarray, e_bench: np.ndarray, h: int = 1) -> tuple[float, float]:
    """HLN-corrected DM on squared loss. Returns (stat, one-sided p that model beats bench)."""
    d = e_model ** 2 - e_bench ** 2
    n = len(d)
    if n < 5 or np.allclose(d, 0):
        return (np.nan, np.nan)
    dbar = d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[: n - k] - dbar)) for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return (np.nan, np.nan)
    dm = dbar / np.sqrt(var)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p_better = stats.t.cdf(dm, df=n - 1)          # small (negative) DM => model loss lower
    return (float(dm), float(p_better))


def pesaran_timmermann(actual: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    """PT (1992) test of directional predictability. Returns (stat, one-sided p)."""
    n = len(actual)
    y, x = (actual > 0).astype(float), (pred > 0).astype(float)
    p_hat = np.mean(y == x)
    py, px = y.mean(), x.mean()
    p_star = py * px + (1 - py) * (1 - px)
    v_p = p_star * (1 - p_star) / n
    v_ps = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
            + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    denom = v_p - v_ps
    if denom <= 0:
        return (np.nan, np.nan)      # e.g. model always predicts "up"
    stat = (p_hat - p_star) / np.sqrt(denom)
    return (float(stat), float(1 - stats.norm.cdf(stat)))


def summarize(actual: np.ndarray, pred: np.ndarray, close: np.ndarray | None = None) -> dict:
    actual, pred = np.asarray(actual, float), np.asarray(pred, float)
    ok = ~(np.isnan(actual) | np.isnan(pred))
    actual, pred = actual[ok], pred[ok]
    close = None if close is None else np.asarray(close, float)[ok]
    err = pred - actual
    out = {
        "n": int(len(actual)),
        "MAE_ret_pct": np.mean(np.abs(err)) * 100,
        "RMSE_ret_pct": np.sqrt(np.mean(err ** 2)) * 100,
        "MAPE_price_pct": np.mean(np.abs(err) / (1 + actual)) * 100,
        "OOS_R2_vs_naive_pct": (1 - np.sum(err ** 2) / np.sum(actual ** 2)) * 100,
    }
    if close is not None:
        out["MAE_price_usd"] = np.mean(np.abs(err) * close)
        out["RMSE_price_usd"] = np.sqrt(np.mean((err * close) ** 2))

    dm, dm_p = diebold_mariano(err, actual)          # naive error = 0 - actual
    out["DM_stat"], out["DM_p_beats_naive"] = dm, dm_p

    # Direction: skip days with no call (pred == 0) or a flat close
    m = (pred != 0) & (actual != 0)
    n_dir = int(m.sum())
    out["n_dir"] = n_dir
    up_share = float(np.mean(actual[actual != 0] > 0)) if np.any(actual != 0) else np.nan
    out["up_day_share_pct"] = up_share * 100
    majority = max(up_share, 1 - up_share)
    out["majority_baseline_pct"] = majority * 100
    if n_dir:
        hits = int(np.sum(np.sign(pred[m]) == np.sign(actual[m])))
        da = hits / n_dir
        lo, hi = wilson_ci(hits, n_dir)
        out.update({
            "dir_acc_pct": da * 100, "dir_ci_low_pct": lo * 100, "dir_ci_high_pct": hi * 100,
            "p_dir_vs_50": stats.binomtest(hits, n_dir, 0.5, alternative="greater").pvalue,
            "p_dir_vs_majority": stats.binomtest(hits, n_dir, majority, alternative="greater").pvalue,
            "pct_predicted_up": float(np.mean(pred[m] > 0)) * 100,
        })
        pt, pt_p = pesaran_timmermann(actual[m], pred[m])
        out["PT_stat"], out["PT_p"] = pt, pt_p
    return out


def evaluation_table(df: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    """One row per model from a back-test/tracker frame with actual_ret, close, pred_<model>."""
    rows = []
    for mname in models:
        col = f"pred_{mname}"
        if col not in df or df[col].notna().sum() == 0:
            continue
        s = summarize(df["actual_ret"].to_numpy(), df[col].to_numpy(),
                      df["close"].to_numpy() if "close" in df else None)
        rows.append({"model": mname, **s})
    return pd.DataFrame(rows).set_index("model")
