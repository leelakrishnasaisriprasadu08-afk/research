"""Zero-API web search helper (DuckDuckGo Lite) with graceful offline fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass
from html import unescape
from urllib.parse import parse_qs, unquote, urlparse

import httpx


@dataclass
class WebResult:
    """Single retrieved web search result."""

    title: str
    url: str
    snippet: str


@dataclass
class WebSearchResponse:
    """Result bundle from a web search attempt."""

    query: str
    results: list[WebResult]
    online: bool
    error: str | None = None


def _strip_tags(raw: str) -> str:
    text = re.sub(r"<[^>]+>", " ", raw)
    return re.sub(r"\s+", " ", unescape(text)).strip()


def _clean_ddg_url(href: str) -> str:
    if "duckduckgo.com/l/?" in href:
        qs = parse_qs(urlparse(href).query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    return href


def search_web(query: str, max_results: int = 5, timeout: float = 10.0) -> WebSearchResponse:
    """Search DuckDuckGo HTML/Lite without an API key; fails gracefully when offline."""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ResearchMoE/0.1"
        }
        with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
            resp = client.post("https://html.duckduckgo.com/html/", data={"q": query})
            resp.raise_for_status()
            html = resp.text

        titles = re.findall(
            r'<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>',
            html,
            re.DOTALL,
        )
        snippets = re.findall(
            r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>|<div[^>]*class="result__snippet"[^>]*>(.*?)</div>',
            html,
            re.DOTALL,
        )

        results: list[WebResult] = []
        for idx, (href, raw_title) in enumerate(titles[:max_results]):
            snip_tuple = snippets[idx] if idx < len(snippets) else ("", "")
            raw_snip = snip_tuple[0] or snip_tuple[1]
            results.append(
                WebResult(
                    title=_strip_tags(raw_title),
                    url=_clean_ddg_url(unescape(href)),
                    snippet=_strip_tags(raw_snip),
                )
            )
        return WebSearchResponse(query=query, results=results, online=True)
    except Exception as exc:
        return WebSearchResponse(
            query=query,
            results=[],
            online=False,
            error=str(exc),
        )


def format_web_context(response: WebSearchResponse) -> str:
    """Format web search results into a compact, citable context block."""
    if not response.online:
        return f"[Web Search Offline/Unavailable: {response.error}]"
    if not response.results:
        return f"[Web Search returned 0 results for: {response.query}]"
    lines = [f"Web Search Results for '{response.query}':"]
    for idx, item in enumerate(response.results, start=1):
        lines.append(f"[{idx}] {item.title}\n    URL: {item.url}\n    Snippet: {item.snippet}")
    return "\n".join(lines)
