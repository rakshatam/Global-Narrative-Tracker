"""Multi-source OSINT news aggregator with SSRF URL/IP/port guards and structured HTML extraction."""

from __future__ import annotations

import datetime
import ipaddress
import json
import logging
import re
import socket
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from email.utils import parsedate_to_datetime
from typing import Any

import cloudscraper
import defusedxml.ElementTree as ET
from bs4 import BeautifulSoup

logger = logging.getLogger(__name__)

MAX_RESPONSE_BYTES = 1_500_000  # 1.5 MB per page cap
MAX_ARTICLE_CHARS = 15_000
MAX_REDIRECTS = 3
SCRAPE_WORKERS = 8
DISCOVERY_WORKERS = 5
REQUEST_TIMEOUT = (4, 7)  # (connect, read) seconds
MAX_AGE_DAYS = 30
ALLOWED_WEB_PORTS = {None, 80, 443}

_THREAD_LOCAL = threading.local()
_GDELT_LOCK = threading.Lock()
_LAST_GDELT_CALL = 0.0

_WIRE_RSS_LOCK = threading.Lock()
_WIRE_RSS_CACHE: tuple[float, list[dict[str, Any]]] = (0.0, [])
_WIRE_CACHE_TTL_S = 120.0

GLOBAL_WIRE_FEEDS = (
    "https://feeds.bbci.co.uk/news/world/rss.xml",
    "https://www.aljazeera.com/xml/rss/all.xml",
    "https://rss.nytimes.com/services/xml/rss/nyt/World.xml",
    "https://www.cnbc.com/id/100727362/device/rss/rss.html",
    "https://feeds.npr.org/1004/rss.xml",
    "https://www.theguardian.com/world/rss",
)

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "that", "this", "into", "over",
        "about", "news", "latest", "update", "today", "report", "global",
    }
)
_REL_AGE_RE = re.compile(r"\b(\d+)\s*(m|min|mins|h|hr|hrs|d|day|days)\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?")


def _get_scraper():
    scraper = getattr(_THREAD_LOCAL, "scraper", None)
    if scraper is None:
        scraper = cloudscraper.create_scraper(
            browser={"browser": "chrome", "platform": "windows", "desktop": True}
        )
        _THREAD_LOCAL.scraper = scraper
    return scraper


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    mapped = getattr(ip, "ipv4_mapped", None)
    if mapped is not None:
        ip = mapped
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_public_url(url: str, *, resolve_dns: bool = True) -> str:
    """Validate URL scheme/port and reject loopback/private/link-local hosts (SSRF guard)."""
    if not url or not isinstance(url, str):
        raise ValueError("Empty URL")

    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme.lower() not in {"http", "https"}:
        raise ValueError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if parsed.username or parsed.password:
        raise ValueError("Credentials in URL are not allowed")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Invalid URL port") from exc
    if port not in ALLOWED_WEB_PORTS:
        raise ValueError(f"Unsupported port: {port}")

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise ValueError("Missing hostname")
    if hostname in {"localhost", "metadata.google.internal"} or hostname.endswith(
        (".local", ".internal", ".localhost")
    ):
        raise ValueError(f"Forbidden internal hostname: {hostname}")

    try:
        if _is_forbidden_ip(hostname):
            raise ValueError(f"Forbidden IP address: {hostname}")
        return url.strip()
    except ValueError as exc:
        if str(exc).startswith("Forbidden IP"):
            raise

    if resolve_dns:
        target_port = port or (443 if parsed.scheme.lower() == "https" else 80)
        try:
            addr_info = socket.getaddrinfo(hostname, target_port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ValueError(f"DNS resolution failed for {hostname}: {exc}") from exc

        if not addr_info:
            raise ValueError(f"No DNS records for {hostname}")
        for entry in addr_info:
            ip_addr = entry[4][0]
            if _is_forbidden_ip(ip_addr):
                raise ValueError(f"Hostname {hostname} resolved to forbidden IP {ip_addr}")

    return url.strip()


def _safe_fetch_bytes(
    url: str,
    *,
    resolve_dns: bool = True,
    extra_headers: dict[str, str] | None = None,
) -> tuple[int, str, str] | None:
    """Fetch HTML/XML/JSON safely with validated redirects, content-type check, and byte cap."""
    scraper = _get_scraper()
    current_url = validate_public_url(url, resolve_dns=resolve_dns)
    req_headers = {
        "Accept-Language": "en-US,en;q=0.9",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    }
    if extra_headers:
        req_headers.update(extra_headers)

    for _ in range(MAX_REDIRECTS + 1):
        resp = scraper.get(
            current_url,
            headers=req_headers,
            timeout=REQUEST_TIMEOUT,
            allow_redirects=False,
            stream=True,
        )
        try:
            if resp.status_code in {301, 302, 303, 307, 308}:
                location = resp.headers.get("Location")
                if not location:
                    return None
                next_url = urllib.parse.urljoin(current_url, location)
                current_url = validate_public_url(next_url, resolve_dns=resolve_dns)
                continue

            if resp.status_code != 200:
                return resp.status_code, "", current_url

            ctype = (resp.headers.get("Content-Type") or "").lower()
            if ctype and not any(
                allowed in ctype
                for allowed in (
                    "text/html",
                    "text/plain",
                    "text/xml",
                    "application/xhtml",
                    "application/xml",
                    "application/rss+xml",
                    "application/atom+xml",
                    "application/json",
                )
            ):
                return None

            content_length = resp.headers.get("Content-Length")
            if content_length and content_length.isdigit() and int(content_length) > MAX_RESPONSE_BYTES:
                return None

            chunks: list[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    break
                chunks.append(chunk)

            encoding = resp.encoding or "utf-8"
            body = b"".join(chunks).decode(encoding, errors="replace")
            return 200, body, current_url
        finally:
            resp.close()

    return None


def parse_to_utc_iso(raw_date: str | None) -> str | None:
    """Normalize RFC-822, GDELT, ISO-8601, or Bing relative timestamps to UTC ISO-8601."""
    if not raw_date:
        return None
    txt = raw_date.strip()
    now = datetime.datetime.now(datetime.timezone.utc)

    if re.fullmatch(r"\d{8}T\d{6}Z", txt):
        try:
            dt = datetime.datetime.strptime(txt, "%Y%m%dT%H%M%SZ").replace(
                tzinfo=datetime.timezone.utc
            )
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass

    rel = _REL_AGE_RE.search(txt)
    if rel and len(txt) < 40:
        val = int(rel.group(1))
        unit = rel.group(2).lower()
        if unit.startswith("m"):
            dt = now - datetime.timedelta(minutes=val)
        elif unit.startswith("h"):
            dt = now - datetime.timedelta(hours=val)
        else:
            dt = now - datetime.timedelta(days=val)
        return dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    try:
        dt = parsedate_to_datetime(txt)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=datetime.timezone.utc)
        return dt.astimezone(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:  # noqa: S110
        pass

    m = _ISO_DATE_RE.search(txt)
    if m:
        candidate = m.group(0).replace(" ", "T")
        try:
            if len(candidate) == 10:
                dt = datetime.datetime.strptime(candidate, "%Y-%m-%d").replace(
                    tzinfo=datetime.timezone.utc
                )
            elif len(candidate) == 16:
                dt = datetime.datetime.strptime(candidate, "%Y-%m-%dT%H:%M").replace(
                    tzinfo=datetime.timezone.utc
                )
            else:
                dt = datetime.datetime.strptime(candidate[:19], "%Y-%m-%dT%H:%M:%S").replace(
                    tzinfo=datetime.timezone.utc
                )
            return dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        except ValueError:
            pass

    return None


def _extract_json_ld(soup: BeautifulSoup) -> tuple[str, str | None]:
    """Extract schema.org articleBody and datePublished from JSON-LD scripts."""
    body_text = ""
    pub_date: str | None = None

    def walk(node: Any) -> None:
        nonlocal body_text, pub_date
        if isinstance(node, list):
            for item in node:
                walk(item)
        elif isinstance(node, dict):
            if not body_text and isinstance(node.get("articleBody"), str):
                body_text = node["articleBody"].strip()
            if not pub_date:
                for key in ("datePublished", "dateCreated", "dateModified"):
                    if isinstance(node.get(key), str):
                        parsed = parse_to_utc_iso(node[key])
                        if parsed:
                            pub_date = parsed
                            break
            for val in node.values():
                if isinstance(val, (dict, list)):
                    walk(val)

    for script in soup.find_all("script", type="application/ld+json"):
        raw = script.string or script.get_text()
        if not raw:
            continue
        try:
            walk(json.loads(raw))
        except Exception as exc:
            logger.debug("Invalid JSON-LD block skipped: %s", exc)
    return body_text, pub_date


def extract_article_metadata(html: str) -> tuple[str, str | None]:
    """Extract clean article text and published_at UTC ISO timestamp from HTML."""
    soup = BeautifulSoup(html, "html.parser")
    ld_body, ld_date = _extract_json_ld(soup)

    pub_date = ld_date
    if not pub_date:
        meta_specs = (
            ("property", "article:published_time"),
            ("name", "pubdate"),
            ("name", "publishdate"),
            ("name", "publish_date"),
            ("name", "DC.date.issued"),
            ("property", "og:updated_time"),
            ("itemprop", "datePublished"),
        )
        for attr, val in meta_specs:
            tag = soup.find("meta", attrs={attr: val})
            if tag and tag.get("content"):
                pub_date = parse_to_utc_iso(tag["content"])
                if pub_date:
                    break
    if not pub_date:
        time_tag = soup.find("time", attrs={"datetime": True})
        if time_tag:
            pub_date = parse_to_utc_iso(time_tag.get("datetime"))

    meta_desc = ""
    for attr, val in (("property", "og:description"), ("name", "description")):
        tag = soup.find("meta", attrs={attr: val})
        if tag and tag.get("content"):
            meta_desc = tag["content"].strip()
            break

    for tag in soup(["script", "style", "noscript", "nav", "header", "footer", "aside"]):
        tag.decompose()

    if len(ld_body) >= 200:
        return ld_body[:MAX_ARTICLE_CHARS], pub_date

    for container in (soup.find("article"), soup.find("main")):
        if container is not None:
            paras = [p.get_text(" ", strip=True) for p in container.find_all("p")]
            text = " ".join(p for p in paras if len(p) > 25)
            if len(text) >= 180:
                return text[:MAX_ARTICLE_CHARS], pub_date

    paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    full_text = " ".join(p for p in paras if len(p) > 20)
    if len(full_text) >= 150:
        return full_text[:MAX_ARTICLE_CHARS], pub_date

    fallback = ld_body or (meta_desc if len(meta_desc) > len(full_text) else full_text)
    return fallback[:MAX_ARTICLE_CHARS], pub_date


def extract_article_text(html: str) -> str:
    """Extract readable paragraph text from HTML while dropping script/style noise."""
    text, _ = extract_article_metadata(html)
    return text


def _unwrap_bing_url(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    if "bing.com" in parsed.netloc.lower() and "apiclick" in parsed.path.lower():
        qs = urllib.parse.parse_qs(parsed.query)
        target = qs.get("url", [None])[0]
        if target and target.startswith(("http://", "https://")):
            return target
    return url


def _topic_keywords(topic: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9]+", topic.lower())
    return [w for w in words if len(w) >= 2 and w not in _STOPWORDS]


def _matches_topic(topic_kws: list[str], *texts: str) -> bool:
    if not topic_kws:
        return True
    combined = " ".join(t.lower() for t in texts if t)
    return any(kw in combined for kw in topic_kws)


def _fetch_bing_rss(topic: str) -> list[dict[str, Any]]:
    encoded = urllib.parse.quote(topic)
    url = f"https://www.bing.com/news/search?q={encoded}&format=rss&qft=sortbydate%3d%221%22"
    fetched = _safe_fetch_bytes(url)
    if not fetched or fetched[0] != 200:
        return []
    items: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(fetched[1])
        for it in root.findall(".//item"):
            raw_link = (it.findtext("link") or "").strip()
            real_url = _unwrap_bing_url(raw_link)
            title = (it.findtext("title") or "").strip()
            raw_desc = it.findtext("description") or ""
            snippet = BeautifulSoup(raw_desc, "html.parser").get_text(" ", strip=True)
            pub_iso = parse_to_utc_iso(it.findtext("pubDate"))
            if real_url.startswith(("http://", "https://")) and title:
                items.append(
                    {
                        "url": real_url,
                        "title": title,
                        "snippet": snippet,
                        "published_at": pub_iso,
                        "source": "bing_rss",
                    }
                )
    except Exception as exc:
        logger.debug("Bing RSS parse failed: %s", exc)
    return items


def _fetch_bing_html(topic: str, qft_param: str, offset: int = 1) -> list[dict[str, Any]]:
    encoded = urllib.parse.quote(topic)
    url = f"https://www.bing.com/news/search?q={encoded}&qft={qft_param}&first={offset}"
    fetched = _safe_fetch_bytes(url)
    if not fetched or fetched[0] != 200:
        return []
    soup = BeautifulSoup(fetched[1], "html.parser")
    results: list[dict[str, Any]] = []
    for card in soup.find_all("div", class_="news-card"):
        a_tag = card.find("a", class_="title")
        if not a_tag:
            continue
        href = (a_tag.get("href") or "").strip()
        title = a_tag.get_text(strip=True)
        if not href.startswith(("http://", "https://")) or not title:
            continue
        snip_el = card.find("div", class_="snippet")
        snippet = snip_el.get_text(" ", strip=True) if snip_el else ""
        src_el = card.find("div", class_="source")
        src_txt = src_el.get_text(" ", strip=True) if src_el else ""
        pub_iso = parse_to_utc_iso(src_txt)
        results.append(
            {
                "url": _unwrap_bing_url(href),
                "title": title,
                "snippet": snippet,
                "published_at": pub_iso,
                "source": "bing_html",
            }
        )
    return results


def _fetch_wire_rss(topic: str) -> list[dict[str, Any]]:
    """Query cached global wire RSS feeds for topic matches."""
    global _WIRE_RSS_CACHE
    now = time.time()
    with _WIRE_RSS_LOCK:
        cached_at, cached_items = _WIRE_RSS_CACHE
        if now - cached_at < _WIRE_CACHE_TTL_S and cached_items:
            all_items = cached_items
        else:
            all_items = []

            def _load_feed(feed_url: str) -> list[dict[str, Any]]:
                out: list[dict[str, Any]] = []
                res = _safe_fetch_bytes(feed_url)
                if not res or res[0] != 200:
                    return out
                try:
                    root = ET.fromstring(res[1])
                    for it in root.findall(".//item")[:20]:
                        link = (it.findtext("link") or "").strip()
                        title = (it.findtext("title") or "").strip()
                        desc_raw = it.findtext("description") or ""
                        snippet = BeautifulSoup(desc_raw, "html.parser").get_text(" ", strip=True)
                        pub_iso = parse_to_utc_iso(it.findtext("pubDate"))
                        if link.startswith(("http://", "https://")) and title:
                            out.append(
                                {
                                    "url": link,
                                    "title": title,
                                    "snippet": snippet,
                                    "published_at": pub_iso,
                                    "source": "wire_rss",
                                }
                            )
                except Exception as exc:
                    logger.debug("Wire RSS parse failed (%s): %s", feed_url, exc)
                return out

            with ThreadPoolExecutor(max_workers=len(GLOBAL_WIRE_FEEDS)) as pool:
                for fut in as_completed([pool.submit(_load_feed, u) for u in GLOBAL_WIRE_FEEDS]):
                    all_items.extend(fut.result())
            _WIRE_RSS_CACHE = (now, all_items)

    kws = _topic_keywords(topic)
    return [
        item for item in all_items if _matches_topic(kws, item["title"], item.get("snippet", ""))
    ]


def _fetch_gdelt(topic: str) -> list[dict[str, Any]]:
    """Fetch recent global OSINT news from GDELT 2.0 DOC API respecting 5s rate-limit cooldown."""
    global _LAST_GDELT_CALL
    now = time.monotonic()
    with _GDELT_LOCK:
        if now - _LAST_GDELT_CALL < 5.5:
            return []
        _LAST_GDELT_CALL = now

    encoded = urllib.parse.quote(topic)
    url = (
        f"https://api.gdeltproject.org/api/v2/doc/doc?query={encoded}"
        "&mode=ArtList&maxrecords=25&format=json&sort=DateDesc&timespan=7d"
    )
    try:
        fetched = _safe_fetch_bytes(url)
        if not fetched or fetched[0] != 200:
            return []
        payload = json.loads(fetched[1])
        out: list[dict[str, Any]] = []
        for art in payload.get("articles", []):
            art_url = (art.get("url") or "").strip()
            title = (art.get("title") or "").strip()
            lang = (art.get("language") or "English").lower()
            if lang and lang != "english":
                continue
            if art_url.startswith(("http://", "https://")) and title:
                out.append(
                    {
                        "url": art_url,
                        "title": title,
                        "snippet": "",
                        "published_at": parse_to_utc_iso(art.get("seendate")),
                        "source": "gdelt",
                    }
                )
        return out
    except Exception as exc:
        logger.debug("GDELT lookup skipped: %s", exc)
        return []


def _is_too_old(pub_iso: str | None) -> bool:
    if not pub_iso:
        return False
    try:
        dt = datetime.datetime.strptime(pub_iso, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=datetime.timezone.utc
        )
        age = datetime.datetime.now(datetime.timezone.utc) - dt
        return age > datetime.timedelta(days=MAX_AGE_DAYS)
    except ValueError:
        return False


def _scrape_candidate(candidate: dict[str, Any]) -> dict[str, Any] | None:
    url = candidate["url"]
    title = candidate["title"]
    snippet = candidate.get("snippet", "")
    pub_iso = candidate.get("published_at")
    domain = urllib.parse.urlparse(url).netloc.lower().removeprefix("www.")

    is_spa_aggregator = domain.endswith("msn.com")

    full_text = ""
    if not is_spa_aggregator:
        try:
            fetched = _safe_fetch_bytes(url, extra_headers={"Referer": "https://www.bing.com/"})
            if fetched and fetched[0] == 200 and fetched[1]:
                extracted_text, html_pub = extract_article_metadata(fetched[1])
                full_text = extracted_text
                if not pub_iso and html_pub:
                    pub_iso = html_pub
        except Exception as exc:
            logger.debug("Article scrape failed (%s): %s", domain, exc)

    if len(full_text) < 150 and len(snippet) >= 80:
        full_text = f"{title}. {snippet}"

    if len(full_text) < 120:
        return None
    if _is_too_old(pub_iso):
        return None

    return {
        "url": url,
        "title": title,
        "domain": domain,
        "full_text": full_text[:MAX_ARTICLE_CHARS],
        "published_at": pub_iso
        or datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def search_and_scrape(topic: str, max_results: int = 15) -> list[dict[str, Any]]:
    """Aggregate fresh OSINT news across Bing RSS/HTML, Wire RSS, and GDELT, then scrape concurrently."""
    topic_kws = _topic_keywords(topic)
    discovery_tasks = [
        ("bing_html_7d", lambda: _fetch_bing_html(topic, "interval%3d%228%22", offset=1)),
        ("bing_html_7d_p2", lambda: _fetch_bing_html(topic, "interval%3d%228%22", offset=11)),
        ("bing_html_newest", lambda: _fetch_bing_html(topic, "sortbydate%3d%221%22", offset=1)),
        ("bing_rss_newest", lambda: _fetch_bing_rss(topic)),
        ("wire_rss", lambda: _fetch_wire_rss(topic)),
        ("gdelt", lambda: _fetch_gdelt(topic)),
    ]

    discovered: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=DISCOVERY_WORKERS) as pool:
        future_map = {pool.submit(fn): name for name, fn in discovery_tasks}
        for fut in as_completed(future_map):
            try:
                discovered.extend(fut.result())
            except Exception as exc:
                logger.debug("OSINT discovery source %s failed: %s", future_map[fut], exc)

    seen_urls: set[str] = set()
    direct_candidates: list[dict[str, Any]] = []
    spa_candidates: list[dict[str, Any]] = []

    discovered.sort(key=lambda c: c.get("published_at") or "", reverse=True)

    for item in discovered:
        url = item["url"]
        if url in seen_urls:
            continue
        if not _matches_topic(topic_kws, item["title"], item.get("snippet", "")):
            continue
        seen_urls.add(url)
        domain = urllib.parse.urlparse(url).netloc.lower()
        if domain.endswith("msn.com"):
            spa_candidates.append(item)
        else:
            direct_candidates.append(item)

    pool_limit = max_results * 2
    candidates = (direct_candidates + spa_candidates)[:pool_limit]
    if not candidates:
        return []

    scraped_items: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(SCRAPE_WORKERS, len(candidates))) as pool:
        futures = [pool.submit(_scrape_candidate, item) for item in candidates]
        for fut in as_completed(futures):
            try:
                result = fut.result()
            except Exception:
                result = None
            if result is not None:
                scraped_items.append(result)

    scraped_items.sort(key=lambda a: a.get("published_at") or "", reverse=True)
    return scraped_items[:max_results]
