"""
Central configuration for the NVDA / NFLX / AMZN forecasting study.

One config replaces the six near-duplicate scripts from the first version.
Every model, firm and data source is defined once here, so the three firms
are guaranteed to be processed with exactly the same methodology.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
PRICE_DIR = DATA_DIR / "prices"
TRACKER_DIR = ROOT / "trackers"
RESULTS_DIR = ROOT / "results"
NEWS_ARCHIVE_DIR = ROOT / "news_archive"
LEGACY_DIR = ROOT / "legacy"          # drop the old CSV/JSON tracker files here

for _p in (PRICE_DIR, TRACKER_DIR, RESULTS_DIR, NEWS_ARCHIVE_DIR, LEGACY_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# ── Sample ────────────────────────────────────────────────────────────────
START_DATE = "2018-01-01"      # price history start
MARKET_PROXY = "QQQ"           # market/sector context features (Nasdaq-100 ETF)

# ── Validation design ─────────────────────────────────────────────────────
MIN_TRAIN_DAYS = 756           # ~3 trading years before the first out-of-sample forecast
REFIT_EVERY = 21               # refit models monthly (~21 trading days) inside the expanding window
CONFORMAL_WINDOW = 250         # last N out-of-sample residuals used for prediction intervals
INTERVAL_COVERAGE = 0.80       # 80% prediction interval (same level as v1)

# ── Sentiment ─────────────────────────────────────────────────────────────
SENTIMENT_ZSCORE_LOOKBACK = 60     # tone is compared to the stock's own trailing average
SENTIMENT_MIN_HISTORY = 10         # days of tone history before z-scoring is used
SENTIMENT_MIN_FIT_DAYS = 40        # labelled days before the fitted (ridge) sentiment model runs
NEWS_CUTOFF_HOUR_ET = 16           # only news published before the 4:00pm ET close on day t is used

FIRMS = {
    "NVDA": {
        "name": "NVIDIA",
        # Any ONE primary term makes an article relevant.
        "primary": ["nvda", "nvidia", "jensen huang"],
        # Secondary terms are ambiguous on their own (e.g. "gpu"), so two are needed
        # (or one, when the article came from a ticker-specific feed).
        "secondary": ["blackwell", "hopper", "rubin", "h100", "h200", "gb200", "cuda",
                      "geforce", "rtx", "ai chip", "ai chips", "gpu", "gpus", "data center"],
        "google_queries": ["NVIDIA stock", "NVDA"],
        "subreddits": ["stocks", "investing", "wallstreetbets", "nvidia", "StockMarket"],
    },
    "NFLX": {
        "name": "Netflix",
        "primary": ["nflx", "netflix", "ted sarandos", "greg peters"],
        "secondary": ["squid game", "stranger things", "bridgerton", "ad tier",
                      "ad-supported", "password sharing", "streaming subscribers",
                      "paid memberships", "streamer"],
        "google_queries": ["Netflix stock", "NFLX"],
        "subreddits": ["stocks", "investing", "wallstreetbets", "netflix", "StockMarket"],
    },
    "AMZN": {
        "name": "Amazon",
        "primary": ["amzn", "amazon", "andy jassy", "aws", "amazon web services", "whole foods"],
        "secondary": ["prime day", "alexa", "kindle", "twitch", "zoox", "project kuiper",
                      "trainium", "fulfillment center"],
        "google_queries": ["Amazon stock", "AMZN"],
        "subreddits": ["stocks", "investing", "wallstreetbets", "amazon", "aws"],
    },
}

TICKERS = list(FIRMS)
