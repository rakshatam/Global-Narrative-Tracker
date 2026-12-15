"""Tests for OSINT date normalization, URL unwrapping, JSON-LD extraction, and topic matching."""

from __future__ import annotations

from app.osint_fetcher import (
    _matches_topic,
    _topic_keywords,
    _unwrap_bing_url,
    extract_article_metadata,
    parse_to_utc_iso,
)


def test_parse_to_utc_iso_formats():
    assert parse_to_utc_iso("Mon, 14 Dec 2026 15:49:00 GMT") == "2026-12-14T15:49:00Z"
    assert parse_to_utc_iso("20261214T231500Z") == "2026-12-14T23:15:00Z"
    assert parse_to_utc_iso("2026-12-14T10:20:30+00:00") == "2026-12-14T10:20:30Z"
    rel = parse_to_utc_iso("2h")
    assert rel is not None and rel.endswith("Z")


def test_unwrap_bing_apiclick_url():
    wrapped = "http://www.bing.com/news/apiclick.aspx?ref=FexRss&url=https%3a%2f%2fwww3.nhk.or.jp%2fnews%2f123&c=abc"
    assert _unwrap_bing_url(wrapped) == "https://www3.nhk.or.jp/news/123"
    assert _unwrap_bing_url("https://bbc.com/news/world") == "https://bbc.com/news/world"


def test_extract_article_metadata_json_ld():
    body = "A" * 220
    html = f"""
    <html>
      <head>
        <script type="application/ld+json">
          {{"@type": "NewsArticle", "datePublished": "2026-12-14T12:00:00Z", "articleBody": "{body}"}}
        </script>
      </head>
      <body><nav>Menu</nav><p>Short</p></body>
    </html>
    """
    text, pub_at = extract_article_metadata(html)
    assert text == body
    assert pub_at == "2026-12-14T12:00:00Z"


def test_topic_matching_filters_off_topic_news():
    kws = _topic_keywords("Japan")
    assert _matches_topic(kws, "Storm chosen as Japan's kanji of the year") is True
    assert _matches_topic(kws, "PC junior earns Gilman Scholarship in US") is False
