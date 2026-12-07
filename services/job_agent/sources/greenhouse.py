from __future__ import annotations

import html
from typing import Any

import httpx

from services.job_agent.schemas import NormalizedJob
from services.job_agent.sources import get_json, is_remote_text


def parse_greenhouse(data: dict[str, Any], company: str) -> list[NormalizedJob]:
    """Normalize a Greenhouse boards API payload."""
    jobs: list[NormalizedJob] = []
    for item in data.get("jobs", []):
        location = (item.get("location") or {}).get("name") or ""
        title = item.get("title") or ""
        jobs.append(
            NormalizedJob(
                source="greenhouse",
                external_id=str(item["id"]),
                url=item["absolute_url"],
                company=company,
                title=title,
                location=location,
                is_remote=is_remote_text(location, title),
                description=html.unescape(item.get("content") or ""),
                raw_salary_text=None,
                published_at=item.get("updated_at") or item.get("first_published"),
            )
        )
    return jobs


def fetch_greenhouse(
    token: str,
    company: str,
    client: httpx.Client | None = None,
) -> list[NormalizedJob]:
    """Fetch and normalize jobs from a public Greenhouse board."""
    url = f"https://boards-api.greenhouse.io/v1/boards/{token}/jobs?content=true"
    return parse_greenhouse(get_json(url, client=client), company)
