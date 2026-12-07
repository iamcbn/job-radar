from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import httpx

USER_AGENT = "JobAgent/1.0 (+read-only-sourcing)"


def get_json(url: str, client: httpx.Client | None = None, retries: int = 3) -> Any:
    """GET JSON with a 10s timeout, clean User-Agent, and retry on 429/5xx."""
    owns_client = client is None
    http = client or httpx.Client(
        timeout=10.0,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    )
    try:
        for attempt in range(retries):
            try:
                resp = http.get(url)
                if resp.status_code == 429 or resp.status_code >= 500:
                    if attempt < retries - 1:
                        time.sleep(0.5 * (2**attempt))
                        continue
                resp.raise_for_status()
                return resp.json()
            except httpx.TransportError:
                if attempt < retries - 1:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
    finally:
        if owns_client:
            http.close()


def is_remote_text(*parts: str | None) -> bool:
    """Return True if any text snippet indicates a remote role."""
    return "remote" in " ".join(p or "" for p in parts).lower()


def epoch_to_iso(value: int | float | None, *, ms: bool = False) -> str | None:
    """Convert Unix timestamp (seconds or milliseconds) to UTC ISO-8601 string."""
    if not isinstance(value, (int, float)):
        return None
    seconds = value / 1000.0 if ms else float(value)
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()
