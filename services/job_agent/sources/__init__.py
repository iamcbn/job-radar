from __future__ import annotations

import html
import html.entities
import re
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Mapping

import httpx

USER_AGENT = "JobAgent/1.0 (+read-only-sourcing)"
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_XML_ENTITIES = frozenset({"amp", "lt", "gt", "quot", "apos"})
_NAMED_ENTITY_RE = re.compile(r"&([a-zA-Z][a-zA-Z0-9]+);")


def strip_html(raw: str) -> str:
    """Strip HTML tags, unescape HTML entities, and collapse whitespace."""
    return " ".join(_HTML_TAG_RE.sub(" ", html.unescape(raw or "")).split())


def sanitize_rss_xml(xml_bytes: bytes | str) -> str:
    """Decode RSS/XML bytes (UTF-8 or Latin-1) and convert HTML named entities to numeric entities."""
    if isinstance(xml_bytes, bytes):
        try:
            text = xml_bytes.decode("utf-8")
        except UnicodeDecodeError:
            text = xml_bytes.decode("latin-1")
    else:
        text = xml_bytes

    def _replace_entity(match: re.Match[str]) -> str:
        name = match.group(1)
        if name in _XML_ENTITIES:
            return match.group(0)
        cp = html.entities.name2codepoint.get(name)
        return f"&#{cp};" if cp is not None else match.group(0)

    return _NAMED_ENTITY_RE.sub(_replace_entity, text)


def parse_rss_date(raw: str | None) -> str | None:
    """Parse an RFC-2822 RSS pubDate into a UTC ISO-8601 string."""
    if not raw or not raw.strip():
        return None
    try:
        dt = parsedate_to_datetime(raw.strip())
    except (TypeError, ValueError):
        return None
    dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return dt.isoformat()


def _request_response(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
    json_body: Any = None,
    client: httpx.Client | None = None,
    retries: int = 3,
) -> httpx.Response:
    """HTTP request with a 10s timeout, clean User-Agent, and retry on 429/5xx."""
    owns_client = client is None
    http = client or httpx.Client(
        timeout=10.0,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )
    req_headers = dict(headers) if headers else None
    try:
        for attempt in range(retries):
            try:
                resp = http.request(
                    method,
                    url,
                    headers=req_headers,
                    params=params,
                    json=json_body,
                )
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt < retries - 1:
                        time.sleep(0.5 * (2**attempt))
                        continue
                resp.raise_for_status()
                return resp
            except httpx.TransportError:
                if attempt < retries - 1:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
    finally:
        if owns_client:
            http.close()


def request_json(
    url: str,
    *,
    method: str = "GET",
    headers: Mapping[str, str] | None = None,
    params: Mapping[str, Any] | None = None,
    json_body: Any = None,
    client: httpx.Client | None = None,
    retries: int = 3,
) -> Any:
    """HTTP JSON request with a 10s timeout, clean User-Agent, and retry on 429/5xx."""
    return _request_response(
        url,
        method=method,
        headers=headers,
        params=params,
        json_body=json_body,
        client=client,
        retries=retries,
    ).json()


def get_json(url: str, client: httpx.Client | None = None, retries: int = 3) -> Any:
    """GET JSON with a 10s timeout, clean User-Agent, and retry on 429/5xx."""
    return request_json(url, client=client, retries=retries)


def get_bytes(url: str, client: httpx.Client | None = None, retries: int = 3) -> bytes:
    """GET raw response bytes with a 10s timeout, clean User-Agent, and retry on 429/5xx."""
    return _request_response(url, client=client, retries=retries).content


def is_remote_text(*parts: str | None) -> bool:
    """Return True if any text snippet indicates a remote role."""
    return "remote" in " ".join(p or "" for p in parts).lower()


def epoch_to_iso(value: int | float | str | None, *, ms: bool = False) -> str | None:
    """Convert Unix timestamp (seconds or milliseconds) to UTC ISO-8601 string."""
    if isinstance(value, str):
        raw = value.strip()
        if not raw.isdigit():
            return None
        num: float = float(raw)
    elif isinstance(value, (int, float)):
        num = float(value)
    else:
        return None
    seconds = num / 1000.0 if ms else num
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()
