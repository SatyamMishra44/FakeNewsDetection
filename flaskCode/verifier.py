"""Live news corroboration and claim-verification module (no paid API key required)."""

from __future__ import annotations

import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

RSS_SEARCH_URL = "https://news.google.com/rss/search"
USER_AGENT = "Mozilla/5.0 (compatible; FakeNewsDetectorV2/1.0)"

CREDIBLE_SOURCES = {
    "reuters",
    "associated press",
    "ap news",
    "bbc",
    "bbc news",
    "cbc",
    "cbc news",
    "cnn",
    "npr",
    "bloomberg",
    "financial times",
    "the guardian",
    "the new york times",
    "new york times",
    "the washington post",
    "washington post",
    "the wall street journal",
    "wall street journal",
    "al jazeera",
    "the hindu",
    "the indian express",
    "indian express",
    "hindustan times",
    "the times of india",
    "times of india",
    "ndtv",
    "the economic times",
    "economic times",
    "mint",
    "livemint",
    "the globe and mail",
    "ctv news",
    "global news",
    "cnbc",
    "yahoo finance",
    "abc news",
    "nbc news",
    "cbs news",
    "politico",
    "axios",
    "france 24",
    "dw",
    "euronews",
    "washington times",
    "anadolu ajansı",
    "anadolu agency",
}

CREDIBLE_DOMAINS = {
    "reuters.com",
    "apnews.com",
    "bbc.com",
    "bbc.co.uk",
    "cbc.ca",
    "cnn.com",
    "npr.org",
    "bloomberg.com",
    "ft.com",
    "theguardian.com",
    "nytimes.com",
    "washingtonpost.com",
    "wsj.com",
    "aljazeera.com",
    "thehindu.com",
    "indianexpress.com",
    "hindustantimes.com",
    "timesofindia.indiatimes.com",
    "ndtv.com",
    "economictimes.indiatimes.com",
    "livemint.com",
    "theglobeandmail.com",
    "ctvnews.ca",
    "globalnews.ca",
    "cnbc.com",
    "finance.yahoo.com",
    "abcnews.go.com",
    "nbcnews.com",
    "cbsnews.com",
    "politico.com",
    "axios.com",
    "france24.com",
    "dw.com",
}

DEBUNK_MARKERS = (
    "fact check",
    "fact-check",
    "debunked",
    "hoax",
    "fake news",
    "false claim",
    "misleading",
    "satire",
    "fabricated",
    "no evidence",
    "doctored",
)

NEGATION_WORDS = {"not", "never", "no", "neither", "denies", "denied", "rejects", "rejected"}

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_DOMAIN_RE = re.compile(r"https?://(?:www\.)?([^/]+)", re.IGNORECASE)
_TRAILING_SOURCE_RE = re.compile(r"\s+-\s+[^-]+$")
_NEWS_STOPWORDS = ENGLISH_STOP_WORDS | {"says", "said", "say", "report", "reports", "according"}

_CACHE_TTL_SECONDS = 300
_CACHE_MAX_ENTRIES = 128
_VERIFY_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CACHE_LOCK = threading.Lock()


def extract_query_terms(raw_text: str, max_terms: int = 9) -> list[str]:
    """Extract representative search keywords, prioritizing lead sentence and proper nouns."""
    if not isinstance(raw_text, str):
        return []

    first_chunk = re.split(r"[.!?\n]", raw_text.strip(), maxsplit=1)[0]
    tokens = _WORD_RE.findall(first_chunk)
    if len(tokens) < 4:
        tokens = _WORD_RE.findall(raw_text)

    seen: set[str] = set()
    proper_or_num: list[str] = []
    other_terms: list[str] = []

    for idx, tok in enumerate(tokens):
        low = tok.lower()
        if low in seen or (low in _NEWS_STOPWORDS and low not in NEGATION_WORDS):
            continue
        if len(low) <= 1 and not low.isdigit():
            continue
        seen.add(low)
        # Capitalized tokens or digits carry strong search signal
        if tok[0].isupper() or tok.isdigit():
            proper_or_num.append(tok)
        else:
            other_terms.append(low)

    ordered = proper_or_num + other_terms
    return ordered[:max_terms]


def build_search_query(raw_text: str, max_terms: int = 9) -> str:
    """Build a concise search query string from an article or headline."""
    return " ".join(extract_query_terms(raw_text, max_terms=max_terms))


def fetch_rss_items(query: str, timeout: float = 6.0, limit: int = 12) -> list[dict[str, str]]:
    """Fetch news items from Google News RSS for a query."""
    if not query.strip():
        return []

    params = urllib.parse.urlencode({"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"})
    url = f"{RSS_SEARCH_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        xml_bytes = resp.read()

    root = ET.fromstring(xml_bytes)
    items: list[dict[str, str]] = []
    for item in root.findall("./channel/item")[:limit]:
        raw_title = (item.findtext("title") or "").strip()
        clean_title = _TRAILING_SOURCE_RE.sub("", raw_title).strip()
        source_el = item.find("source")
        source_name = (source_el.text or "").strip() if source_el is not None and source_el.text else ""
        source_url = source_el.attrib.get("url", "") if source_el is not None else ""
        link = (item.findtext("link") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()

        items.append(
            {
                "title": clean_title,
                "link": link,
                "source": source_name or "Unknown Source",
                "source_url": source_url,
                "pub_date": pub_date,
            }
        )
    return items


def _is_credible_source(source_name: str, source_url: str) -> bool:
    name_low = source_name.strip().lower()
    if name_low in CREDIBLE_SOURCES:
        return True
    match = _DOMAIN_RE.match(source_url or "")
    if match:
        domain = match.group(1).lower()
        return any(domain == d or domain.endswith(f".{d}") for d in CREDIBLE_DOMAINS)
    return False


def _content_tokens(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _WORD_RE.findall(text)
        if len(tok) > 1 and tok.lower() not in _NEWS_STOPWORDS
    }


def _score_match(claim_tokens: set[str], headline_title: str) -> float:
    if not claim_tokens:
        return 0.0
    head_tokens = _content_tokens(headline_title)
    if not head_tokens:
        return 0.0
    overlap = len(claim_tokens & head_tokens)
    recall = overlap / len(claim_tokens)
    jaccard = overlap / len(claim_tokens | head_tokens)
    return round(0.7 * recall + 0.3 * jaccard, 4)


def verify_claim_live(
    raw_text: str,
    fetcher=fetch_rss_items,
    max_articles: int = 5,
) -> dict[str, Any]:
    """Cross-check a headline or article claim against live news search results."""
    use_cache = fetcher is fetch_rss_items
    cache_key = f"{raw_text.strip().lower()}::{max_articles}"
    if use_cache:
        now = time.monotonic()
        with _CACHE_LOCK:
            cached = _VERIFY_CACHE.get(cache_key)
            if cached and (now - cached[0]) < _CACHE_TTL_SECONDS:
                return {**cached[1], "cached": True}

    query = build_search_query(raw_text, max_terms=9)
    if not query:
        return {
            "status": "Unverified",
            "summary": "Could not extract enough search keywords from the input.",
            "query": "",
            "match_count": 0,
            "credible_match_count": 0,
            "articles": [],
        }

    try:
        items = fetcher(query)
        # Retry once with fewer focused terms if an overly specific query returned nothing
        if not items:
            shorter_query = build_search_query(raw_text, max_terms=5)
            if shorter_query and shorter_query != query:
                query = shorter_query
                items = fetcher(query)
    except Exception as exc:
        return {
            "status": "Unavailable",
            "summary": f"Live news lookup could not complete ({type(exc).__name__}).",
            "query": query,
            "match_count": 0,
            "credible_match_count": 0,
            "articles": [],
        }

    lead_text = re.split(r"[.!?\n]", raw_text.strip(), maxsplit=1)[0]
    claim_tokens = _content_tokens(lead_text)
    if len(claim_tokens) < 3:
        claim_tokens = _content_tokens(raw_text)
    claim_negations = {t.lower() for t in _WORD_RE.findall(lead_text)} & NEGATION_WORDS

    scored_articles: list[dict[str, Any]] = []
    debunk_hits = 0
    negation_mismatch_hits = 0

    for item in items:
        title = item.get("title", "")
        title_low = title.lower()
        similarity = _score_match(claim_tokens, title)
        credible = _is_credible_source(item.get("source", ""), item.get("source_url", ""))
        is_debunk = any(marker in title_low for marker in DEBUNK_MARKERS)

        head_negations = {t.lower() for t in _WORD_RE.findall(title_low)} & NEGATION_WORDS
        negation_mismatch = bool(claim_negations ^ head_negations) and similarity >= 0.45

        if similarity >= 0.35:
            if is_debunk:
                debunk_hits += 1
            if negation_mismatch:
                negation_mismatch_hits += 1

        scored_articles.append(
            {
                "title": title,
                "source": item.get("source", "Unknown Source"),
                "link": item.get("link", ""),
                "pub_date": item.get("pub_date", ""),
                "credible_source": credible,
                "similarity": similarity,
                "is_debunk": is_debunk,
                "negation_mismatch": negation_mismatch,
            }
        )

    scored_articles.sort(
        key=lambda a: (a["similarity"], a["credible_source"]),
        reverse=True,
    )
    relevant = [a for a in scored_articles if a["similarity"] >= 0.35]
    strong = [a for a in scored_articles if a["similarity"] >= 0.48]
    credible_relevant = [a for a in relevant if a["credible_source"]]

    if debunk_hits > 0:
        status = "Disputed"
        summary = (
            f"Found {debunk_hits} live fact-check or debunking article(s) matching this topic."
        )
    elif negation_mismatch_hits > 0 and len(strong) > 0:
        status = "Disputed"
        summary = (
            "Live coverage matches the topic, but contains conflicting negation/denial wording. "
            "Check the linked sources carefully."
        )
    elif len(strong) >= 2 or (len(credible_relevant) >= 1 and len(relevant) >= 2):
        status = "Corroborated"
        summary = (
            f"Corroborated by {len(relevant)} matching live news report(s)"
            + (
                f" including {len(credible_relevant)} major outlet(s)."
                if credible_relevant
                else "."
            )
        )
    elif len(relevant) >= 1:
        status = "Partial Match"
        summary = (
            f"Found {len(relevant)} partially related news item(s), but not enough matching "
            "coverage to fully confirm the claim."
        )
    else:
        status = "No Match Found"
        summary = (
            "No matching recent news coverage found. This can happen for fabricated claims, "
            "very old/local stories, or overly narrow wording."
        )

    result = {
        "status": status,
        "summary": summary,
        "query": query,
        "match_count": len(relevant),
        "credible_match_count": len(credible_relevant),
        "articles": relevant[:max_articles],
        "cached": False,
    }
    if use_cache and status != "Unavailable":
        with _CACHE_LOCK:
            if len(_VERIFY_CACHE) >= _CACHE_MAX_ENTRIES:
                oldest_key = min(_VERIFY_CACHE, key=lambda k: _VERIFY_CACHE[k][0])
                _VERIFY_CACHE.pop(oldest_key, None)
            _VERIFY_CACHE[cache_key] = (time.monotonic(), result)
    return result
