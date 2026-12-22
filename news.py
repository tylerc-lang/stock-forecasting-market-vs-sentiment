"""
News collection with timestamps, a strict information cutoff, relevance
filtering, de-duplication and a raw archive.

Fixes vs v1:
  * Every article now carries its publish time. Only articles published in
    (close of day t-1, close of day t] are used for the forecast made at
    close t, so no news from after the forecast origin can leak in. v1 used
    whatever the feeds returned, with no dates at all (RSS feeds keep
    articles for days, so the same story was scored on several days).
  * Relevance used substring matching, so "ring" (AMZN keyword) matched
    "during"/"bring", "wednesday" (NFLX) matched any Wednesday date, and
    "streaming"/"subscriber" pulled in unrelated companies. Now: whole-word
    regex, one primary term OR two secondary terms required.
  * Dead/unusable sources removed (feeds.reuters.com was shut down in 2020;
    the Seeking Alpha scrape returned navigation links, not headlines;
    the rsshub AP mirror is unreliable). Nasdaq and CNBC feeds added.
  * Duplicate stories (same headline syndicated across outlets) are collapsed.
  * Raw headlines are archived to news_archive/<TICKER>/<date>.jsonl so the
    sentiment model can be re-scored later with a different method.
"""

from __future__ import annotations

import calendar
import json
import re
import time
from dataclasses import asdict, dataclass
from typing import Optional

import pandas as pd
import requests

from calendar_utils import close_timestamp_utc, prev_trading_day
from config import NEWS_ARCHIVE_DIR, NEWS_CUTOFF_HOUR_ET

HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                         "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}

GENERAL_FEEDS = [
    ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
    ("MarketWatch", "https://feeds.marketwatch.com/marketwatch/realtimeheadlines/"),
    ("CNBC", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
    ("CNBC Tech", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=19854910"),
    ("BBC Business", "https://feeds.bbci.co.uk/news/business/rss.xml"),
    ("Financial Times", "https://www.ft.com/technology?format=rss"),
]


@dataclass
class Article:
    title: str
    summary: str
    source: str
    feed_type: str               # symbol | search | general | social
    url: str = ""
    published_utc: Optional[str] = None
    upvotes: int = 0

    @property
    def published(self) -> Optional[pd.Timestamp]:
        return pd.Timestamp(self.published_utc) if self.published_utc else None


_TAG = re.compile(r"<[^>]+>")
def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", _TAG.sub(" ", text or "")).strip()


def _entry_time(entry) -> Optional[str]:
    for key in ("published_parsed", "updated_parsed"):
        t = getattr(entry, key, None) or (entry.get(key) if hasattr(entry, "get") else None)
        if t:
            return pd.Timestamp(calendar.timegm(t), unit="s", tz="UTC").isoformat()
    return None


def fetch_rss(url: str, source: str, feed_type: str, limit: int = 100) -> list[Article]:
    import feedparser
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        feed = feedparser.parse(resp.content)
    except Exception as e:
        print(f"    ⚠️  {source}: {e}")
        return []
    arts = []
    for e in feed.entries[:limit]:
        title = _clean(getattr(e, "title", ""))
        if feed_type == "search" and " - " in title:      # Google News appends " - Publisher"
            title = title.rsplit(" - ", 1)[0]
        arts.append(Article(title=title, summary=_clean(getattr(e, "summary", ""))[:600],
                            source=source, feed_type=feed_type, url=getattr(e, "link", ""),
                            published_utc=_entry_time(e)))
    return arts


def fetch_reddit(ticker: str, name: str, subreddits: list[str]) -> list[Article]:
    arts = []
    for sub in subreddits:
        url = (f"https://www.reddit.com/r/{sub}/search.json?q={ticker}+OR+{name}"
               f"&restrict_sr=1&sort=new&limit=100&t=week")
        try:
            r = requests.get(url, headers=HEADERS, timeout=15)
            r.raise_for_status()
            for post in r.json().get("data", {}).get("children", []):
                p = post.get("data", {})
                arts.append(Article(
                    title=p.get("title", ""), summary=(p.get("selftext") or "")[:600],
                    source=f"Reddit r/{sub}", feed_type="social",
                    url="https://reddit.com" + p.get("permalink", ""),
                    published_utc=pd.Timestamp(p.get("created_utc", 0), unit="s", tz="UTC").isoformat(),
                    upvotes=int(p.get("score", 0))))
        except Exception as e:
            print(f"    ⚠️  Reddit r/{sub}: {e}")
        time.sleep(1.0)
    return arts


def fetch_finviz(ticker: str) -> list[Article]:
    """Finviz news table; date cells look like 'Dec-16-25 08:30AM' or just '09:15AM'."""
    try:
        from bs4 import BeautifulSoup
        r = requests.get(f"https://finviz.com/quote.ashx?t={ticker}", headers=HEADERS, timeout=15)
        r.raise_for_status()
    except Exception as e:
        print(f"    ⚠️  Finviz: {e}")
        return []
    soup = BeautifulSoup(r.text, "html.parser")
    table = soup.find(id="news-table") or soup.find("table", {"class": "fullview-news-outer"})
    arts, cur_date = [], None
    for row in table.find_all("tr") if table else []:
        a, td = row.find("a"), row.find("td")
        if not a or not td:
            continue
        stamp = td.get_text(strip=True).split()
        try:
            if len(stamp) == 2:
                cur_date = stamp[0]
                tstr = stamp[1]
            else:
                tstr = stamp[0]
            if cur_date in ("Today", None):
                d = pd.Timestamp.now(tz="America/New_York").strftime("%b-%d-%y")
            else:
                d = cur_date
            ts = pd.Timestamp(pd.to_datetime(f"{d} {tstr}", format="%b-%d-%y %I:%M%p"),
                              tz="America/New_York").tz_convert("UTC").isoformat()
        except Exception:
            ts = None
        arts.append(Article(title=a.get_text(strip=True), summary="", source="Finviz",
                            feed_type="symbol", url=a.get("href", ""), published_utc=ts))
    return arts


def gather_news(ticker: str, cfg: dict) -> tuple[list[Article], dict]:
    from urllib.parse import quote_plus
    jobs = [
        ("Yahoo Finance", lambda: fetch_rss(
            f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US",
            "Yahoo Finance", "symbol")),
        ("Nasdaq", lambda: fetch_rss(
            f"https://www.nasdaq.com/feed/rssoutbound?symbol={ticker.lower()}", "Nasdaq", "symbol")),
        ("Google News", lambda: sum((fetch_rss(
            f"https://news.google.com/rss/search?q={quote_plus(q + ' when:3d')}&hl=en-US&gl=US&ceid=US:en",
            "Google News", "search") for q in cfg["google_queries"]), [])),
        ("General feeds", lambda: sum((fetch_rss(u, s, "general") for s, u in GENERAL_FEEDS), [])),
        ("Reddit", lambda: fetch_reddit(ticker, cfg["name"], cfg["subreddits"])),
        ("Finviz", lambda: fetch_finviz(ticker)),
    ]
    all_arts, counts = [], {}
    for name, fn in jobs:
        try:
            arts = fn()
        except Exception as e:
            print(f"    ✗  {name}: {e}")
            arts = []
        counts[name] = len(arts)
        all_arts.extend(arts)
        print(f"    ✓  {name:<15} {len(arts):>4} items")
    return all_arts, counts


# ── relevance ─────────────────────────────────────────────────────────────

def _pattern(terms: list[str]) -> re.Pattern:
    return re.compile(r"\b(" + "|".join(re.escape(t) for t in terms) + r")\b", re.IGNORECASE)


def is_relevant(article: Article, cfg: dict) -> bool:
    text = f"{article.title} {article.summary}"
    if _pattern(cfg["primary"]).search(text):
        return True
    hits = {m.lower() for m in _pattern(cfg["secondary"]).findall(text)}
    need = 1 if article.feed_type == "symbol" else 2
    return len(hits) >= need


# ── time window + de-dup ──────────────────────────────────────────────────

def window_for_origin(origin_date) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(close of previous session, close of origin session] in UTC."""
    end = close_timestamp_utc(origin_date, NEWS_CUTOFF_HOUR_ET)
    start = close_timestamp_utc(prev_trading_day(origin_date), NEWS_CUTOFF_HOUR_ET)
    return start, end


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", t.lower()).strip()


def dedupe(arts: list[Article], jaccard: float = 0.8) -> list[Article]:
    kept, seen = [], []
    for a in sorted(arts, key=lambda x: x.published_utc or ""):
        toks = set(_norm_title(a.title).split())
        if not toks:
            continue
        if any(len(toks & s) / len(toks | s) >= jaccard for s in seen):
            continue
        seen.append(toks)
        kept.append(a)
    return kept


def select_for_origin(arts: list[Article], cfg: dict, origin_date) -> tuple[list[Article], dict]:
    start, end = window_for_origin(origin_date)
    stats = {"fetched": len(arts), "undated": 0, "outside_window": 0, "irrelevant": 0}
    keep = []
    for a in arts:
        if a.published is None:
            stats["undated"] += 1; continue
        if not (start < a.published <= end):
            stats["outside_window"] += 1; continue
        if not is_relevant(a, cfg):
            stats["irrelevant"] += 1; continue
        keep.append(a)
    before = len(keep)
    keep = dedupe(keep)
    stats["duplicates"] = before - len(keep)
    stats["used"] = len(keep)
    return keep, stats


def archive(ticker: str, origin_date, arts: list[Article]) -> None:
    d = NEWS_ARCHIVE_DIR / ticker
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{pd.Timestamp(origin_date).date()}.jsonl"
    with open(path, "w") as f:
        for a in arts:
            f.write(json.dumps(asdict(a)) + "\n")
