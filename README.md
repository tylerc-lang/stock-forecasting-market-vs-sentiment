# Next-Day Stock Forecasting: Market Data vs. News Sentiment

**NVIDIA (NVDA) · Netflix (NFLX) · Amazon (AMZN)**
Tyler Chung & Amiruthaa Amudharasan, Cal Poly San Luis Obispo, Senior Project (2026)

Can historical market data or financial news sentiment predict next-day stock returns? We tested four market-data models (AR, ridge, random forest, gradient boosting) and three sentiment signals against naive benchmarks.

## Key findings

- **No model beat a naive "tomorrow = today" forecast.** Across 1,436 out-of-sample days per stock (Mar 2021 – Dec 2026), no Diebold–Mariano p-value was below 0.15.
- **Directional accuracy was 48–52%**, never significantly above the 51–53% you get from always guessing the more common direction.
- **Sentiment did no better than market data** on the ~110 days per stock where both exist (May – Dec 2026).
- **Our first version reported up to 90% accuracy, and it was wrong.** Same-day features leaked the answer into the model, and forecast dates were misaligned by a session. The original setup still scored 87.9% on a simulated random walk. This repo contains the corrected pipeline plus tests that catch that kind of leakage.

The results are consistent with the efficient market hypothesis for large, heavily covered stocks.

![Directional accuracy by model and firm](results/fig_directional_accuracy.png)
*Directional accuracy with 95% confidence intervals. Blue: market-data models (expanding-window back-test). Orange: sentiment signals on matched days. Dashed line: majority-direction baseline.*

![Cumulative squared error vs naive](results/fig_cumulative_error_vs_naive.png)
*Cumulative squared error saved relative to the naive forecast. Lines above zero mean the model beat naive; most drift below.*

The full paper is in this repo as a PDF. Detailed tables are in `results/RESULTS.md`.

---

## Quick start

```bash
pip install -r requirements.txt
python -m textblob.download_corpora     # only if you also want TextBlob

python -m pytest -q          # 1. leakage + alignment tests (should be 9 passed)
python backtest.py           # 2. historical back-test, 3 firms (~5-10 min; --fast for a quick run)
python repair_trackers.py    # 3. re-align the original live tracking files (legacy/)
python run_daily.py          # 4. daily live forecast (all models + sentiment) -> trackers/
python report.py             # 5. tables, figures and results/RESULTS.md for the paper
```

`run_daily.py` can be run once per trading day after the close; it always forecasts from the last completed close to the next NYSE session.

## Files

| File | What it does |
|---|---|
| `config.py` | Firms, keywords, sources and validation settings, all in one place |
| `calendar_utils.py` | NYSE trading calendar (holidays included) |
| `prices.py` | Yahoo Finance prices. Completed sessions only, cached for offline runs |
| `features.py` | Leak-free feature engineering. Target = r(t+1) |
| `market_models.py` | Naive, HistMean, AR(BIC), Ridge, Random Forest, Gradient Boosting; expanding-window back-test; conformal intervals; permutation importance |
| `news.py` | Timestamped news collection, 4pm-ET cutoff, relevance filter, de-duplication, archive |
| `sentiment.py` | Finance lexicon + Loughran-McDonald + VADER (+ optional FinBERT); abnormal-tone and fitted sentiment models |
| `evaluation.py` | MAE/RMSE/MAPE, OOS R², Diebold-Mariano, Wilson CIs, binomial and Pesaran-Timmermann tests |
| `backtest.py` | Runs the historical back-test for all three firms |
| `run_daily.py` | Daily live forecasts. One tracker per firm |
| `repair_trackers.py` | Re-aligns the v1 tracker files |
| `report.py` | Results tables, figures, `RESULTS.md` |
| `tests/test_leakage.py` | Proves there is no look-ahead (see below) |

---

## What was wrong in v1, and the fix

### 1. Contemporaneous leakage in the market models (the big one)
v1 built row *t* with rolling means, volatility, RSI, MA distance, high-low range and
volume change, all computed **including day t's return**, and then trained the model
to predict **day t's return** (`mdl.fit(train[feature_cols], train["return"])`). The
model learned to reconstruct today's return from statistics that already contained it.

**Demo:** on a simulated *random walk*, where nothing can be predicted, the v1 setup
reports **87.9% back-test directional accuracy**. The fixed pipeline reports ~50%
(see `test_planted_leak_is_detected_and_clean_model_is_not_magic`). This is very likely
why v1 showed 80-90% for Netflix.

**Fix:** row *t* holds only information known at the close of *t*; the target is
r(t+1) = Close(t+1)/Close(t) − 1. A test recomputes every feature on truncated
histories and confirms nothing changes when future data is added.

### 2. The AR model "predicted" a return that was already known
`ar_lag_features` put r(t−1)…r(t−p) on the row whose target was r(t), and the live
forecast used the last row. So it re-predicted today's return instead of tomorrow's.
**Fix:** the AR model uses r(t), r(t−1), … to predict r(t+1).

### 3. AR lag chosen on the test set (look-ahead selection bias)
`best_lag = min(results, key=rmse)` chose the lag by its **test-set** RMSE.
**Fix:** the lag is chosen by BIC on the training window only, at every refit.

### 4. Forecast target misaligned with the price used
`target_date = next weekday after the run date`. Running at 12:30am meant the last
close was from the day before the run, so the target was **two sessions** ahead
while the return was still measured from the older close. Holidays were also treated
as trading days, and the sentiment scripts' `period="30d"` download could return
today's **intraday** price as "last close."
**Fix:** forecast origin = last completed session; target = next NYSE session after
it; actuals are filled in return space from one adjusted series.
`repair_trackers.py` re-aligns the old files and reports how many rows were affected.

### 5. Sentiment "self-learning" switched the lexicon off
Weights were multiplied by 0.85 every day that the overlapping 30-day accuracy was
below 50%, with no way to recover. In the original NVDA sentiment memory file, the strong-keyword
weights fell from 3.0 to **0.0000026**.
**Fix:** no ad-hoc re-weighting. The fitted sentiment model is a ridge regression
re-estimated on an expanding window.

### 6. The sentiment model's "good price accuracy" was an artifact
`pred_return = tanh(score × 0.01) × 0.02`. A typical score of ±2 implies a predicted
move of about 0.04%, so the sentiment price forecast was essentially "tomorrow = today."
Its MAE matched the market models because it *was* the naive forecast.
**Fix:** every model is compared with an explicit Naive benchmark (Diebold-Mariano
test). Sign-only sentiment signals are scored on direction only.

### 7. Raw tone is upward-biased
News and Reddit skew positive, so `sign(score)` says "UP" most days.
**Fix:** *abnormal* tone is today's tone z-scored against the stock's own prior
60 days, in the spirit of Tetlock (2007).

### 8. News relevance and timing
Substring matching meant AMZN's keyword "ring" matched "du**ring**", and NFLX's
"wednesday" matched any date. RSS items had no dates, so old stories were scored
again on later days. Reuters' feed was discontinued in 2020, and the Seeking Alpha
scrape returned menu links.
**Fix:** whole-word matching, one primary term or two secondary terms required, only
articles published between the previous close and the forecast-day close, near-duplicate
headlines collapsed, dead sources removed, raw headlines archived for re-scoring.

### 9. Other
The NVDA market file was indented four spaces, so it raised `IndentationError`.
Copy-paste docstrings said "nvda/" in the other firms' files. The ±80% bands were
not calibrated; they are now split-conformal intervals from out-of-sample residuals.

---

## Evaluation design

- **Expanding-window walk-forward validation.** The first forecast uses ~3 years of
  training data (756 days). Models are refit every 21 trading days on all data before
  the forecast origin. Scaling, regularisation and lag selection are fitted inside each
  training window only.
- **Benchmarks.** *Naive* (random walk, r̂ = 0) for error metrics. *HistMean* (training
  average return). The *majority-direction* base rate for direction: stocks rise on
  ~52-55% of days, so 53% accuracy is not skill.
- **Tests.** Diebold-Mariano (Harvey-Leybourne-Newbold version) against naive on
  squared error; binomial test of directional accuracy against 50% and against the base
  rate; Pesaran-Timmermann test of directional predictability; Wilson 95% CIs.
- **Leakage controls.** Unit tests (truncation invariance, train-before-forecast, a
  planted leak that must be detected) plus a **placebo test** that reruns the pipeline
  with shuffled training targets. Accuracy should fall to the base rate.
- **Matched comparison.** Sentiment exists only for days you collected it live.
  `report.py` therefore compares market and sentiment models **on the same dates**.
  The market forecasts for those dates come from the back-test, which only ever uses
  information up to day *t*.
- **Interpretability.** Out-of-sample permutation importance shows which engineered
  features carried signal.

## Results

See **Key findings** at the top, and `results/RESULTS.md` for every table (by firm, pooled, and the matched market-vs-sentiment sample).

---


## Limitations
- Sentiment exists only for the live-collection period (about 70 trading days per firm).
  Free news feeds have no historical archive, so sentiment cannot be back-tested over
  years like the market models. A paid or academic archive (GDELT, RavenPack, Dow Jones
  DNA) would remove this constraint.
- The v1 sentiment scores were produced with drifting weights (see bug 5). Their sign
  and abnormal-tone versions are usable; their magnitudes are not.
- Results measure forecast accuracy, not trading profit (no costs or slippage).
