"""
Sentiment scoring and the sentiment forecasting model.

What was wrong in v1:
  1. The "self-learning" step multiplied the keyword weights by 0.85 on every
     run where 30-day accuracy was < 50%. Because the 30-day windows overlap,
     the same bad days were punished again and again, and nothing could
     recover them (boosting only happened at >= 65%). By December the strong
     keyword weights had decayed from 3.0 to 0.0000026 (see your
     nvda_sentiment_memory.json) — the lexicon was effectively switched off
     and the model ran on TextBlob alone.
  2. The score-to-return mapping tanh(score * 0.01) * 0.02 means a typical
     score of +/-2 implies a predicted move of ~0.04%. The sentiment
     "price forecast" was therefore almost identical to the naive
     "tomorrow = today" forecast, which is why its MAE/RMSE looked similar to
     the market models. That was not evidence of price-level skill.
  3. Raw tone is positively biased (financial news and Reddit skew upbeat),
     so sign(raw score) mostly says "UP" whatever happens.

What this version does:
  * Article tone = average of available finance-appropriate scorers:
      - Loughran-McDonald finance dictionary (via pysentiment2, if installed)
      - VADER (handles negation, intensity, punctuation)
      - built-in finance lexicon with negation handling (always available)
      - FinBERT transformer (optional, --finbert)
  * Daily features: news tone, social tone, dispersion, share negative,
    attention (article count), Reddit engagement.
  * Rule model: ABNORMAL tone, i.e. today's tone z-scored against the stock's
    own trailing 60-day tone (in the spirit of Tetlock 2007's pessimism index).
  * Fitted model: once >= 40 labelled days exist, a ridge regression of r(t+1)
    on the sentiment features, refit each day on an expanding window. Its
    predicted return comes from data, not a hand-picked scale.
"""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pandas as pd

from config import SENTIMENT_MIN_FIT_DAYS, SENTIMENT_MIN_HISTORY, SENTIMENT_ZSCORE_LOOKBACK

# ── built-in finance lexicon (fallback + complement) ─────────────────────
POS = {
    "beat", "beats", "record", "surge", "surges", "soar", "soars", "jump", "jumps", "rally",
    "rallies", "bullish", "upgrade", "upgraded", "outperform", "outperforms", "raise", "raises",
    "raised", "strong", "stronger", "growth", "gain", "gains", "profit", "profitable", "boost",
    "boosts", "exceed", "exceeds", "exceeded", "accelerate", "accelerates", "expansion",
    "approval", "approved", "partnership", "win", "wins", "rebound", "rebounds", "upside",
    "optimistic", "momentum", "breakthrough", "demand", "buyback",
}
NEG = {
    "miss", "misses", "missed", "crash", "crashes", "plunge", "plunges", "fall", "falls",
    "drop", "drops", "tank", "tanks", "slump", "slumps", "downgrade", "downgraded",
    "underperform", "cut", "cuts", "loss", "losses", "lawsuit", "sued", "probe", "antitrust",
    "fine", "fined", "ban", "bans", "sanctions", "restriction", "restrictions", "weak",
    "weaker", "warning", "warns", "layoffs", "decline", "declines", "slowdown", "slowing",
    "bearish", "risk", "risks", "concern", "concerns", "headwind", "headwinds", "outage",
    "strike", "recall", "investigation", "disappoint", "disappoints", "disappointing",
    "selloff", "sell-off", "tariff", "tariffs", "churn",
}
NEGATORS = {"not", "no", "never", "without", "fails", "failed", "despite", "isn't", "wasn't",
            "didn't", "doesn't", "won't", "can't"}
_TOKEN = re.compile(r"[a-z][a-z\-']+")


def lexicon_score(text: str) -> float:
    """Net tone in [-1, 1]; a negator within 3 tokens flips a hit."""
    toks = _TOKEN.findall(text.lower())
    pos = neg = 0
    for i, t in enumerate(toks):
        s = 1 if t in POS else -1 if t in NEG else 0
        if s and any(w in NEGATORS for w in toks[max(0, i - 3): i]):
            s = -s
        pos += s > 0
        neg += s < 0
    return 0.0 if pos + neg == 0 else (pos - neg) / (pos + neg)


@lru_cache(maxsize=1)
def _lm():
    try:
        import pysentiment2 as ps
        return ps.LM()
    except Exception:
        return None


@lru_cache(maxsize=1)
def _vader():
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except Exception:
        return None


@lru_cache(maxsize=1)
def _finbert():
    from transformers import pipeline
    return pipeline("text-classification", model="ProsusAI/finbert", top_k=None, truncation=True)


def score_text(text: str, use_finbert: bool = False) -> dict:
    out = {"lex": lexicon_score(text)}
    lm = _lm()
    if lm is not None:
        out["lm"] = float(lm.get_score(lm.tokenize(text))["Polarity"])
    v = _vader()
    if v is not None:
        out["vader"] = v.polarity_scores(text)["compound"]
    if use_finbert:
        probs = {d["label"]: d["score"] for d in _finbert()(text[:512])[0]}
        out["finbert"] = probs.get("positive", 0) - probs.get("negative", 0)
    out["tone"] = float(np.mean(list(out.values())))
    return out


def score_article(article, use_finbert: bool = False) -> float:
    """Headline counts twice as much as the summary."""
    t = score_text(article.title, use_finbert)["tone"]
    if article.summary:
        s = score_text(article.summary, use_finbert)["tone"]
        return (2 * t + s) / 3
    return t


def daily_features(articles, use_finbert: bool = False) -> dict:
    if not articles:
        return {"n_articles": 0, "n_sources": 0, "tone_mean": np.nan, "tone_std": np.nan,
                "frac_pos": np.nan, "frac_neg": np.nan, "net_pos": np.nan,
                "news_tone": np.nan, "social_tone": np.nan,
                "log_attention": 0.0, "reddit_engagement": 0.0}
    tones = np.array([score_article(a, use_finbert) for a in articles])
    social = np.array([a.feed_type == "social" for a in articles])
    up = np.array([max(a.upvotes, 0) for a in articles], float)
    f = {
        "n_articles": len(articles),
        "n_sources": len({a.source for a in articles}),
        "tone_mean": tones.mean(),
        "tone_std": tones.std() if len(tones) > 1 else 0.0,
        "frac_pos": np.mean(tones > 0.05),
        "frac_neg": np.mean(tones < -0.05),
        "news_tone": tones[~social].mean() if (~social).any() else np.nan,
        "social_tone": (np.average(tones[social], weights=np.log1p(up[social]) + 1)
                        if social.any() else np.nan),
        "log_attention": np.log1p(len(articles)),
        "reddit_engagement": np.log1p(up[social].sum()) if social.any() else 0.0,
    }
    f["net_pos"] = f["frac_pos"] - f["frac_neg"]
    return f


# ── forecasting ───────────────────────────────────────────────────────────

FIT_FEATURES = ["tone_z", "net_pos", "attention_z", "news_tone", "social_tone"]


def add_abnormal_features(hist: pd.DataFrame) -> pd.DataFrame:
    """z-scores vs the PRIOR `lookback` days only (shifted, so day t never sees itself)."""
    h = hist.sort_index().copy()
    lb, mp = SENTIMENT_ZSCORE_LOOKBACK, SENTIMENT_MIN_HISTORY
    for src, dst in (("tone_mean", "tone_z"), ("log_attention", "attention_z")):
        mu = h[src].shift(1).rolling(lb, min_periods=mp).mean()
        sd = h[src].shift(1).rolling(lb, min_periods=mp).std()
        h[dst] = (h[src] - mu) / sd.replace(0, np.nan)
    return h


def sentiment_forecast(hist: pd.DataFrame, vol20: float) -> dict:
    """
    hist: daily sentiment features indexed by origin_date, with column `actual_ret`
          (r(t+1), NaN where not yet realised). The LAST row is today's origin.
    Returns rule-based and (if enough history) fitted forecasts for r(t+1).
    """
    h = add_abnormal_features(hist)
    today = h.iloc[-1]
    out = {"tone_z": today.get("tone_z", np.nan)}

    z = today.get("tone_z", np.nan)
    if pd.notna(z):
        out["rule_mode"] = "abnormal_tone"
        out["rule_pred_ret"] = float(np.clip(z, -3, 3) * 0.1 * vol20)
    elif pd.notna(today.get("tone_mean")):
        # cold start (<10 days of history): raw tone, flagged so it can be excluded later
        out["rule_mode"] = "cold_start_raw_tone"
        out["rule_pred_ret"] = float(np.sign(today["tone_mean"]) * 0.1 * vol20)
    else:
        out["rule_mode"] = "no_news"
        out["rule_pred_ret"] = 0.0

    train = h.iloc[:-1].dropna(subset=["actual_ret"])
    train = train.dropna(subset=["tone_z", "attention_z"])
    if len(train) >= SENTIMENT_MIN_FIT_DAYS and pd.notna(z):
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        X = train[FIT_FEATURES].fillna(0.0).to_numpy()
        model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-1, 4, 20)))
        model.fit(X, train["actual_ret"].to_numpy())
        x = h[FIT_FEATURES].iloc[[-1]].fillna(0.0).to_numpy()
        out["fit_pred_ret"] = float(model.predict(x)[0])
        out["fit_n_train"] = len(train)
    else:
        out["fit_pred_ret"] = np.nan
        out["fit_n_train"] = len(train)
    return out
