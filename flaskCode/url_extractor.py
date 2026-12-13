"""Safe HTML news-article extraction and domain reputation classification."""

from __future__ import annotations

import ipaddress
import re
import socket
import urllib.parse
import urllib.request
from typing import Any

from bs4 import BeautifulSoup

from verifier import CREDIBLE_DOMAINS

USER_AGENT = "Mozilla/5.0 (compatible; FakeNewsDetectorV2/1.0)"
MAX_DOWNLOAD_BYTES = 2 * 1024 * 1024  # 2 MB cap

LOW_CREDIBILITY_OR_SATIRE_DOMAINS = {
    "theonion.com": "Satire",
    "babylonbee.com": "Satire",
    "clickhole.com": "Satire",
    "waterfordwhispersnews.com": "Satire",
    "worldnewsdailyreport.com": "Satire / Fabricated",
    "empirenews.net": "Satire / Fabricated",
    "infowars.com": "Low Credibility / Conspiracy",
    "naturalnews.com": "Low Credibility / Pseudoscience",
}

_NOISY_TAGS = ("script", "style", "nav", "header", "footer", "aside", "form", "noscript", "svg")
_WHITESPACE_RE = re.compile(r"\s+")


def _validate_public_http_url(url: str) -> tuple[str, str]:
    """Ensure URL is http/https and does not resolve to private/loopback networks."""
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("URL must start with http:// or https:// and include a valid domain.")

    hostname = (parsed.hostname or "").lower()
    if not hostname or hostname in ("localhost", "localhost.localdomain"):
        raise ValueError("Localhost URLs are not allowed.")

    try:
        addr_info = socket.getaddrinfo(hostname, None)
    except socket.gaierror as exc:
        raise ValueError(f"Could not resolve domain '{hostname}'.") from exc

    for info in addr_info:
        ip_str = info[4][0].split("%")[0]
        ip_obj = ipaddress.ip_address(ip_str)
        if (
            ip_obj.is_private
            or ip_obj.is_loopback
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_reserved
            or ip_obj.is_unspecified
        ):
            raise ValueError("Private or internal network addresses are not allowed.")

    domain = hostname[4:] if hostname.startswith("www.") else hostname
    return parsed.geturl(), domain


def classify_domain(domain: str) -> dict[str, str]:
    """Return a basic domain reputation label for the extracted URL."""
    d = domain.lower()
    for low_domain, label in LOW_CREDIBILITY_OR_SATIRE_DOMAINS.items():
        if d == low_domain or d.endswith(f".{low_domain}"):
            return {"tier": "flagged", "label": f"Flagged Domain ({label})"}

    for cred_domain in CREDIBLE_DOMAINS:
        if d == cred_domain or d.endswith(f".{cred_domain}"):
            return {"tier": "credible", "label": "Recognized Major Outlet"}

    return {"tier": "neutral", "label": "Standard Web Domain"}


def fetch_url_html(url: str, timeout: float = 8.0) -> str:
    """Fetch HTML content from a validated public HTTP(S) URL."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        content_type = (resp.headers.get("Content-Type") or "").lower()
        if content_type and "html" not in content_type and "text" not in content_type:
            raise ValueError(f"Unsupported content type '{content_type}'. Expected an HTML web page.")
        raw_bytes = resp.read(MAX_DOWNLOAD_BYTES + 1)
        if len(raw_bytes) > MAX_DOWNLOAD_BYTES:
            raw_bytes = raw_bytes[:MAX_DOWNLOAD_BYTES]
        encoding = resp.headers.get_content_charset() or "utf-8"
        return raw_bytes.decode(encoding, errors="replace")


def parse_article_html(html_text: str) -> tuple[str, str]:
    """Extract clean article title and body text from raw HTML."""
    soup = BeautifulSoup(html_text, "html.parser")

    title = ""
    for meta_attr in ({"property": "og:title"}, {"name": "twitter:title"}):
        tag = soup.find("meta", attrs=meta_attr)
        if tag and tag.get("content"):
            title = tag["content"].strip()
            break
    if not title and soup.find("h1"):
        title = soup.find("h1").get_text(" ", strip=True)
    if not title and soup.title:
        title = soup.title.get_text(" ", strip=True)
    title = _WHITESPACE_RE.sub(" ", title).strip()

    for tag_name in _NOISY_TAGS:
        for el in soup.find_all(tag_name):
            el.decompose()

    container = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = []
    seen = set()
    for p in container.find_all("p"):
        txt = _WHITESPACE_RE.sub(" ", p.get_text(" ", strip=True)).strip()
        if len(txt.split()) >= 6 and txt not in seen:
            seen.add(txt)
            paragraphs.append(txt)

    if not paragraphs and container is not soup:
        for p in soup.find_all("p"):
            txt = _WHITESPACE_RE.sub(" ", p.get_text(" ", strip=True)).strip()
            if len(txt.split()) >= 6 and txt not in seen:
                seen.add(txt)
                paragraphs.append(txt)

    body = "\n\n".join(paragraphs[:40])
    return title, body


def extract_article_from_url(url: str, fetcher=fetch_url_html) -> dict[str, Any]:
    """Validate URL, fetch page, extract headline + body, and assess domain tier."""
    normalized_url, domain = _validate_public_http_url(url)
    html_text = fetcher(normalized_url)
    title, body = parse_article_html(html_text)

    combined = f"{title}\n\n{body}".strip() if body else title
    if len(combined.split()) < 5:
        raise ValueError(
            "Could not extract enough article text from that URL (the site may block scraping or require JavaScript)."
        )

    reputation = classify_domain(domain)
    return {
        "url": normalized_url,
        "domain": domain,
        "domain_reputation": reputation,
        "title": title,
        "body": body,
        "extracted_text": combined,
        "word_count": len(combined.split()),
    }
