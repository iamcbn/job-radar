from __future__ import annotations

import html
import re
from typing import Any

import httpx

from services.job_agent.schemas import NormalizedJob
from services.job_agent.sources import get_json, is_remote_text

_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(raw: str) -> str:
    return " ".join(_HTML_TAG_RE.sub(" ", html.unescape(raw or "")).split())


def parse_workable(data: dict[str, Any], company: str) -> list[NormalizedJob]:
    """Normalize a Workable public widget API payload."""
    jobs: list[NormalizedJob] = []
    for item in data.get("jobs", []):
        external_id = str(item.get("shortcode") or item.get("id") or "").strip()
        url = (item.get("url") or item.get("shortlink") or item.get("application_url") or "").strip()
        if not external_id or not url:
            continue

        title = item.get("title") or ""
        loc_parts: list[str] = []
        for part in (item.get("city"), item.get("state"), item.get("country")):
            text = str(part or "").strip()
            if text and text not in loc_parts:
                loc_parts.append(text)
        location = ", ".join(loc_parts)

        jobs.append(
            NormalizedJob(
                source="workable",
                external_id=external_id,
                url=url,
                company=company,
                title=title,
                location=location,
                is_remote=bool(item.get("telecommuting")) or is_remote_text(location, title),
                description=_strip_html(item.get("description") or ""),
                raw_salary_text=None,
                published_at=item.get("published_on") or item.get("created_at") or None,
            )
        )
    return jobs


def fetch_workable(
    slug: str,
    company: str,
    client: httpx.Client | None = None,
) -> list[NormalizedJob]:
    """Fetch and normalize jobs from a public Workable widget board."""
    url = f"https://apply.workable.com/api/v1/widget/accounts/{slug}?details=true"
    return parse_workable(get_json(url, client=client), company)
