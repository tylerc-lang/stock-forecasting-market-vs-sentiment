"""
Build the results tables and figures for the paper.

    python report.py

Reads results/backtest_<T>.csv (from backtest.py), trackers/<T>_daily.csv
(from run_daily.py) and legacy/<T>_sentiment_realigned.csv (from
repair_trackers.py), and writes:

  results/table_market_by_firm.csv     every market model, every firm
  results/table_market_pooled.csv      all three firms pooled
  results/table_matched_sample.csv     market vs sentiment on the SAME days
  results/fig_directional_accuracy.png
  results/fig_cumulative_error_vs_naive.png
  results/RESULTS.md                   the tables + plain-language findings
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import FIRMS, LEGACY_DIR, RESULTS_DIR, TRACKER_DIR
from evaluation import evaluation_table

MARKET = ["Naive", "HistMean", "AR", "Ridge", "RandomForest", "GradientBoost"]
LEARNED = ["AR", "Ridge", "RandomForest", "GradientBoost"]
SENT_NEW = ["SentimentRule", "SentimentFit"]
SENT_LEGACY = ["SentimentV1", "SentimentSign", "SentimentAbnormal"]
DIRECTION_ONLY = {"SentimentSign", "SentimentAbnormal"}   # magnitude is a placeholder
COLS = ["n", "MAE_ret_pct", "RMSE_ret_pct", "MAE_price_usd", "OOS_R2_vs_naive_pct",
        "DM_p_beats_naive", "dir_acc_pct", "dir_ci_low_pct", "dir_ci_high_pct",
        "majority_baseline_pct", "p_dir_vs_50", "p_dir_vs_majority", "PT_p"]

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def load_backtests() -> dict[str, pd.DataFrame]:
    out = {}
    for t in FIRMS:
        p = RESULTS_DIR / f"backtest_{t}.csv"
        if p.exists():
            out[t] = pd.read_csv(p, parse_dates=["origin_date", "target_date"])
    return out


def load_sentiment(t: str) -> pd.DataFrame:
    frames = []
    p = TRACKER_DIR / f"{t}_daily.csv"
    if p.exists():
        d = pd.read_csv(p, parse_dates=["origin_date"])
        d = d[d["sent_rule_mode"] != "cold_start_raw_tone"]
        frames.append(d[["origin_date"] + [f"pred_{m}" for m in SENT_NEW]])
    p = LEGACY_DIR / f"{t}_sentiment_realigned.csv"
    if p.exists():
        d = pd.read_csv(p, parse_dates=["origin_date"])
        d = d[d["origin_method"] == "matched_close"]
        frames.append(d[["origin_date"] + [f"pred_{m}" for m in SENT_LEGACY]])
    if not frames:
        return pd.DataFrame()
    s = frames[0]
    for f in frames[1:]:
        s = s.merge(f, on="origin_date", how="outer")
    return s


def fmt_table(df: pd.DataFrame) -> str:
    keep = [c for c in COLS if c in df]
    d = df[keep].copy()
    for c in d:
        if c.startswith("p_") or c.endswith("_p") or c.startswith("DM_p"):
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else ("<0.001" if v < 0.001 else f"{v:.3f}"))
        elif c == "n":
            d[c] = d[c].astype(int).astype(str)
        else:
            d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}")
    return d.to_markdown()


def findings(by_firm: pd.DataFrame, matched: pd.DataFrame) -> list[str]:
    lines = []
    for t, g in by_firm.groupby(level=0):
        g = g.droplevel(0)
        learned = g.loc[g.index.intersection(LEARNED)]
        if learned.empty:
            continue
        best_da = learned["dir_acc_pct"].idxmax()
        r = learned.loc[best_da]
        sig_dm = learned.index[learned["DM_p_beats_naive"] < 0.05].tolist()
        sig_dir = learned.index[learned["p_dir_vs_majority"] < 0.05].tolist()
        lines.append(
            f"- **{t}** ({int(r['n'])} out-of-sample days): best directional accuracy "
            f"{best_da} {r['dir_acc_pct']:.1f}% (95% CI {r['dir_ci_low_pct']:.1f}–{r['dir_ci_high_pct']:.1f}%) "
            f"vs {r['majority_baseline_pct']:.1f}% from always guessing the majority direction. "
            f"Models significantly beating naive on squared error (DM, 5%): "
            f"{', '.join(sig_dm) if sig_dm else 'none'}. "
            f"Models significantly beating the majority baseline on direction: "
            f"{', '.join(sig_dir) if sig_dir else 'none'}.")
    if not matched.empty:
        for t, g in matched.groupby(level=0):
            g = g.droplevel(0)
            s = g.loc[g.index.intersection(SENT_NEW + SENT_LEGACY)]
            m = g.loc[g.index.intersection(LEARNED)]
            if s.empty or m.empty:
                continue
            lines.append(
                f"- **{t} matched sample** (n = {int(g['n'].max())} common days): best market model "
                f"{m['dir_acc_pct'].idxmax()} {m['dir_acc_pct'].max():.1f}% vs best sentiment signal "
                f"{s['dir_acc_pct'].idxmax()} {s['dir_acc_pct'].max():.1f}% directional accuracy.")
    return lines


def plot_direction(by_firm: pd.DataFrame, matched: pd.DataFrame):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    firms = list(dict.fromkeys(by_firm.index.get_level_values(0)))
    fig, axes = plt.subplots(1, len(firms), figsize=(4.2 * len(firms), 3.6), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, firms):
        g = by_firm.loc[t]
        rows = [(m, g.loc[m], BLUE) for m in LEARNED + ["HistMean"] if m in g.index]
        if not matched.empty and t in matched.index.get_level_values(0):
            mg = matched.loc[t]
            rows += [(f"{m}*", mg.loc[m], ORANGE) for m in SENT_NEW + SENT_LEGACY
                     if m in mg.index and pd.notna(mg.loc[m].get("dir_acc_pct"))]
        for i, (name, r, col) in enumerate(rows):
            ax.plot([r["dir_ci_low_pct"], r["dir_ci_high_pct"]], [i, i], color=col, lw=2,
                    solid_capstyle="round")
            ax.plot(r["dir_acc_pct"], i, "o", ms=8, color=col, mec="white", mew=2)
        base = g["majority_baseline_pct"].iloc[0]
        ax.axvline(base, color=INK2, lw=1, ls="--")
        ax.axvline(50, color=GRID, lw=1)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9, color=INK)
        ax.set_ylim(len(rows) - 0.5, -1.1)
        ax.text(base - 0.4, -0.85, f"majority baseline {base:.0f}%", color=INK2,
                fontsize=8, va="center", ha="right")
        ax.set_title(t, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Directional accuracy, % (95% CI)", fontsize=9, color=INK2)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="x", color=GRID, lw=0.6)
    fig.text(0.01, 0.01, "Blue: market-data models (expanding-window back-test).  "
             "Orange*: sentiment signals, on the live days where sentiment exists.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(RESULTS_DIR / "fig_directional_accuracy.png", dpi=180)
    plt.close(fig)


def plot_cum_error(bts: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(bts), figsize=(4.2 * len(bts), 3.4), sharey=False)
    axes = np.atleast_1d(axes)
    colors = dict(zip(LEARNED, [BLUE, ORANGE, AQUA, YELLOW]))
    for ax, (t, bt) in zip(axes, bts.items()):
        naive_se = bt["actual_ret"] ** 2
        for m in LEARNED:
            diff = (naive_se - (bt["actual_ret"] - bt[f"pred_{m}"]) ** 2).cumsum() * 1e4
            ax.plot(bt["origin_date"], diff, color=colors[m], lw=2, label=m)
        ax.axhline(0, color=INK2, lw=1)
        ax.set_title(t, fontsize=11, color=INK, loc="left")
        ax.set_ylabel("Cumulative squared error saved vs naive (%²)", fontsize=8, color=INK2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(axis="y", color=GRID, lw=0.6)
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(0.01, 0.01, "Above 0 and rising = the model is beating the random-walk forecast.",
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(RESULTS_DIR / "fig_cumulative_error_vs_naive.png", dpi=180)
    plt.close(fig)


def main():
    bts = load_backtests()
    if not bts:
        print("No back-tests found. Run: python backtest.py"); return

    by_firm = pd.concat({t: evaluation_table(bt, MARKET) for t, bt in bts.items()})
    by_firm.to_csv(RESULTS_DIR / "table_market_by_firm.csv")
    pooled = evaluation_table(pd.concat(bts.values()), MARKET).drop(
        columns=["MAE_price_usd", "RMSE_price_usd"], errors="ignore")
    pooled.to_csv(RESULTS_DIR / "table_market_pooled.csv")

    matched_parts = {}
    for t, bt in bts.items():
        s = load_sentiment(t)
        if s.empty:
            continue
        m = bt.merge(s, on="origin_date", how="inner")
        if len(m) >= 5:
            tab = evaluation_table(m, LEARNED + ["Naive"] + SENT_NEW + SENT_LEGACY)
            for mm in DIRECTION_ONLY & set(tab.index):     # magnitude meaningless for sign-only signals
                tab.loc[mm, ["MAE_ret_pct", "RMSE_ret_pct", "MAE_price_usd", "RMSE_price_usd",
                             "OOS_R2_vs_naive_pct", "DM_p_beats_naive"]] = np.nan
            matched_parts[t] = tab
    matched = pd.concat(matched_parts) if matched_parts else pd.DataFrame()
    if not matched.empty:
        matched.to_csv(RESULTS_DIR / "table_matched_sample.csv")

    plot_direction(by_firm, matched)
    plot_cum_error(bts)

    md = ["# Results (auto-generated by report.py)\n",
          "All forecasts are out-of-sample: each one uses only data available at the close of day t "
          "to predict the return from close t to close t+1.\n",
          "## Key findings\n", *findings(by_firm, matched), "",
          "## Market-data models, by firm (expanding-window back-test)\n"]
    for t in bts:
        md += [f"### {t}\n", fmt_table(by_firm.loc[t]), ""]
    md += ["## Pooled across NVDA, NFLX, AMZN\n", fmt_table(pooled), ""]
    if not matched.empty:
        md += ["## Market vs sentiment on the same days (matched sample)\n",
               "Sign-only sentiment signals have no meaningful magnitude, so their error metrics are blank.\n"]
        for t in matched_parts:
            md += [f"### {t}\n", fmt_table(matched.loc[t]), ""]
    md += ["## Column guide\n",
           "- `MAE_ret_pct`/`RMSE_ret_pct`: error in next-day return, percentage points",
           "- `OOS_R2_vs_naive_pct`: % of naive squared error removed (negative = worse than naive)",
           "- `DM_p_beats_naive`: Diebold–Mariano p-value that the model's squared error is lower than naive",
           "- `dir_acc_pct` with 95% Wilson CI; `majority_baseline_pct` = accuracy of always guessing the more common direction",
           "- `p_dir_vs_majority`: binomial p-value vs that baseline; `PT_p`: Pesaran–Timmermann p-value",
           "", "![](fig_directional_accuracy.png)", "", "![](fig_cumulative_error_vs_naive.png)"]
    (RESULTS_DIR / "RESULTS.md").write_text("\n".join(md))
    print("\n".join(findings(by_firm, matched)))
    print(f"\nWrote tables, figures and RESULTS.md to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
