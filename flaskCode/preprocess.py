"""Shared text preprocessing and dataset-debiasing helpers for training and serving."""

import html
import re

# Leading wire-service datelines such as "WASHINGTON (Reuters) - ", "WASHINGTON () - ", "NEW YORK (IFR) - "
_DATELINE_RE = re.compile(
    r"^\s*(?:[A-Z0-9\s,./-]{0,50}\([A-Za-z\s]*\)\s*[-–—]\s*|[A-Z]{2,}(?:[A-Z\s,./-]*[A-Z])?\s+[-–—]\s+)"
)
_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+|pic\.twitter\.com/\S+)", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_LEAKAGE_PHRASES_RE = re.compile(
    r"\b(?:reuters|thomson reuters|getty images?|featured image(?:\s+via)?|21st century wire|read more)\b",
    re.IGNORECASE,
)
_CLICKBAIT_TAG_RE = re.compile(
    r"(?:\((?:video|images?|watch|audio|details|tweet)\)|\[(?:video|images?|watch)\])",
    re.IGNORECASE,
)
_APOSTROPHE_RE = re.compile(r"['’`]")
# Rejoin space-separated contractions from scraped text (e.g., "didn t" -> "didnt", "you ve" -> "youve")
_SPLIT_NEG_CONTRACTION_RE = re.compile(r"\b([a-z]+n)\s+t\b")
_SPLIT_PRON_CONTRACTION_RE = re.compile(
    r"\b(i|you|we|they|he|she|it|that|there|here|who|what|where)\s+(ve|re|ll)\b"
)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def strip_body_dateline(body: str) -> str:
    """Remove leading newsroom/wire datelines from article body text."""
    if not isinstance(body, str):
        return ""
    return _DATELINE_RE.sub("", body.lstrip(), count=1)


def clean_text(text: str) -> str:
    """Normalize and debias news text identically for training and inference."""
    if not isinstance(text, str):
        return ""

    cleaned = html.unescape(text)
    cleaned = _DATELINE_RE.sub("", cleaned.lstrip(), count=1)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _CLICKBAIT_TAG_RE.sub(" ", cleaned)
    cleaned = _LEAKAGE_PHRASES_RE.sub(" ", cleaned)
    cleaned = cleaned.lower()
    cleaned = _APOSTROPHE_RE.sub("", cleaned)
    cleaned = _NON_ALNUM_RE.sub(" ", cleaned)
    cleaned = _SPLIT_NEG_CONTRACTION_RE.sub(r"\1t", cleaned)
    cleaned = _SPLIT_PRON_CONTRACTION_RE.sub(r"\1\2", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def prepare_article(title: str, body: str) -> str:
    """Combine title and body after stripping body datelines, then normalize."""
    safe_title = title if isinstance(title, str) else ""
    safe_body = strip_body_dateline(body) if isinstance(body, str) else ""
    combined = f"{safe_title} {safe_body}".strip()
    return clean_text(combined)
