# Next-Day Stock Forecasting: Market Data vs. News Sentiment

**NVIDIA (NVDA) · Netflix (NFLX) · Amazon (AMZN)**<br>
Tyler Chung & Amiruthaa Amudharasan, Cal Poly San Luis Obispo, Senior Project (2026)<br>
**[Read the paper (PDF)](Chung_Amudharasan_Senior_Project.pdf)** · [All results tables](results/RESULTS.md)

## Research question

Can past market data or financial news sentiment predict a stock's next-day return better than a naive forecast? We tested four market-data models (AR, ridge, random forest, gradient boosting) and three sentiment signals.

**Answer: no.** Across 4,308 out-of-sample forecasts per model (1,436 trading days for each of 3 stocks, Mar 2021 – Dec 2026), no model significantly beat the naive forecast.

## Key findings

- **No model significantly beat the naive "tomorrow's price = today's price" forecast.** No Diebold–Mariano p-value was below 0.15.
- **The four models got direction right 48–52% of the time**, never significantly better than always guessing the more common direction (50–53%).
- **Sentiment did no better than market data** on the ~110 days per stock where we have both (May – Dec 2026).
- **Our first version showed up to 90% accuracy, and it was wrong.** Same-day information leaked into the model and forecast dates were off. That setup scored 87.9% even on simulated random data. [How we fixed it](#what-went-wrong-in-our-first-version)

Pooled results, all three stocks:

| Model | Directional accuracy | 95% CI | Squared error vs. naive | DM p-value |
|---|---|---|---|---|
| AR | 50.7% | 49.2–52.1% | 0.16% worse | 0.65 |
| Ridge | 49.9% | 48.4–51.4% | 1.35% worse | 0.99 |
| Random forest | 49.6% | 48.1–51.1% | 0.98% worse | 0.90 |
| Gradient boosting | 50.5% | 49.0–52.0% | 1.60% worse | 0.98 |
| *Always guess the more common direction* | *51.5%* | | | |

![Directional accuracy by model and firm](results/fig_directional_accuracy.png)
*Directional accuracy with 95% confidence intervals. Blue: market-data models. Orange: sentiment signals on matched days. Dashed line: always guessing the more common direction.*

![Cumulative squared error vs naive](results/fig_cumulative_error_vs_naive.png)
*Cumulative squared error saved relative to the naive forecast. Above zero means the model is beating naive; most lines drift below.*

## What went wrong in our first version

Two errors produced the 90% number.

### 1. Contemporaneous leakage in the market models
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

### 2. Forecast target misaligned with the price used
`target_date = next weekday after the run date`. Running at 12:30am meant the last
close was from the day before the run, so the target was **two sessions** ahead
while the return was still measured from the older close. Holidays were also treated
as trading days, and the sentiment scripts' `period="30d"` download could return
today's **intraday** price as "last close."

**Fix:** forecast origin = last completed session; target = next NYSE session after
it; actuals are filled in return space from one adjusted series.
`repair_trackers.py` re-aligns the old files and reports how many rows were affected.
Of the 209 live market forecasts we had logged, 182 pointed at the wrong day
(`legacy/realignment_summary.csv`).

<details>
<summary><b>Seven smaller problems we also fixed</b></summary>

#### The AR model "predicted" a return that was already known
`ar_lag_features` put r(t−1)…r(t−p) on the row whose target was r(t), and the live
forecast used the last row. So it re-predicted today's return instead of tomorrow's.

**Fix:** the AR model uses r(t), r(t−1), … to predict r(t+1).

#### AR lag chosen on the test set (look-ahead selection bias)
`best_lag = min(results, key=rmse)` chose the lag by its **test-set** RMSE.

**Fix:** the lag is chosen by BIC on the training window only, at every refit.

#### Sentiment "self-learning" switched the lexicon off
Weights were multiplied by 0.85 every day that the overlapping 30-day accuracy was
below 50%, with no way to recover. In the original NVDA sentiment memory file, the strong-keyword
weights fell from 3.0 to **0.0000026**.

**Fix:** no ad-hoc re-weighting. The fitted sentiment model is a ridge regression
re-estimated on an expanding window.

#### The sentiment model's "good price accuracy" was an artifact
`pred_return = tanh(score × 0.01) × 0.02`. A typical score of ±2 implies a predicted
move of about 0.04%, so the sentiment price forecast was essentially "tomorrow = today."
Its MAE matched the market models because it *was* the naive forecast.

**Fix:** every model is compared with an explicit Naive benchmark (Diebold-Mariano
test). Sign-only sentiment signals are scored on direction only.

#### Raw tone is upward-biased
News and Reddit skew positive, so `sign(score)` says "UP" most days.

**Fix:** *abnormal* tone is today's tone z-scored against the stock's own recent
history, in the spirit of Tetlock (2007). The reported results use the prior 20 runs;
the live script uses 60 days.

#### News relevance and timing
Substring matching meant AMZN's keyword "ring" matched "du**ring**", and NFLX's
"wednesday" matched any date. RSS items had no dates, so old stories were scored
again on later days. Reuters' feed was discontinued in 2020, and the Seeking Alpha
scrape returned menu links.

**Fix:** whole-word matching, one primary term or two secondary terms required, only
articles published between the previous close and the forecast-day close, near-duplicate
headlines collapsed, dead sources removed, raw headlines archived for re-scoring.

#### Other
The NVDA market file was indented four spaces, so it raised `IndentationError`.
Copy-paste docstrings said "nvda/" in the other firms' files. The ±80% bands were
not calibrated; they are now split-conformal intervals from out-of-sample residuals.

</details>

## Evaluation design

- **Expanding-window walk-forward validation.** The first forecast uses ~3 years of
  training data (756 days). Models are refit every 21 trading days on all data before
  the forecast origin. Scaling, regularisation and lag selection are fitted inside each
  training window only.
- **Benchmarks.** *Naive* (random walk, r̂ = 0) for error metrics. *HistMean* (training
  average return). The *majority-direction* base rate for direction: the more common
  direction covers 50-53% of days in this sample, so 53% accuracy is not skill.
- **Tests.** Diebold-Mariano (Harvey-Leybourne-Newbold version) against naive on
  squared error; binomial test of directional accuracy against 50% and against the base
  rate; Pesaran-Timmermann test of directional predictability; Wilson 95% CIs.
- **Leakage controls.** Unit tests (truncation invariance, train-before-forecast, a
  planted leak that must be detected) plus a **placebo test** that reruns the pipeline
  with shuffled training targets. Accuracy should fall to the base rate.
- **Matched comparison.** Sentiment exists only for days we collected it live.
  `report.py` therefore compares market and sentiment models **on the same dates**.
  The market forecasts for those dates come from the back-test, which only ever uses
  information up to day *t*.
- **Interpretability.** Out-of-sample permutation importance shows which engineered
  features carried signal.

## Reproduce it

```bash
pip install -r requirements.txt
python -m pytest -q          # leakage and alignment tests (9 should pass)
python report.py             # rebuild every table and figure from the saved forecasts
```

To rerun everything from scratch (needs internet for Yahoo Finance prices):

```bash
python backtest.py           # full back-test, about 5-10 min (--fast for a quick run)
python repair_trackers.py    # re-align the original forecast logs
python report.py
```

A fresh back-test downloads prices up to today, so its numbers will move slightly from the paper's. `python run_daily.py` makes a live forecast for the next trading session.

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
| `repair_trackers.py` | Re-aligns our original live forecast logs to the correct trading days |
| `report.py` | Results tables, figures, `RESULTS.md` |
| `tests/test_leakage.py` | Checks for look-ahead, including a planted leak it must catch |
| `results/` | Every back-test forecast, metrics table and figure |
| `legacy/` | Forecast logs from our first version (data, not old code), plus the corrected copies. The sentiment comparison and the paper's alignment audit are built from these |

## Limitations

- Sentiment covers only about 110 trading days per stock, because free news feeds have no archive. That can rule out large effects, not small ones.
- The original sentiment scores used drifting keyword weights, so their direction is usable but their size is not.
- Three large, heavily covered tech and media stocks. Results may differ for smaller companies or intraday horizons.
- We measure forecast accuracy, not trading profit (no costs or slippage).

## Future research

- Build a longer sentiment sample from the timestamped headline archive and re-score it with FinBERT or Loughran–McDonald.
- Combine market and sentiment features in one model to see if sentiment adds anything.
- Focus on event days such as earnings, where news is most likely to matter.

## Contributions

Tyler Chung and Amiruthaa Amudharasan chose the research question, stocks, data sources and comparison design, collected the live sentiment data, ran the analysis, checked the results and wrote the conclusions.

Feedback from our project professor prompted the leakage review. We used AI tools (Claude) to help find the leakage and date errors, rewrite the original scripts into one tested pipeline, and implement the validation and statistical tests. The paper's appendix has the full AI statement.
