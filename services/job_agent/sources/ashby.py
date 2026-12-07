from __future__ import annotations

from typing import Any

import httpx

from services.job_agent.schemas import NormalizedJob
from services.job_agent.sources import get_json, is_remote_text


def parse_ashby(data: dict[str, Any], company: str) -> list[NormalizedJob]:
    """Normalize an Ashby posting API payload including compensation."""
    jobs: list[NormalizedJob] = []
    for item in data.get("jobs", []):
        location = item.get("location") or ""
        workplace = item.get("workplaceType") or ""
        comp = item.get("compensation") or {}
        salary_text = (
            comp.get("compensationTierSummary")
            or comp.get("scrapeableCompensationSalarySummary")
            or None
        )
        jobs.append(
            NormalizedJob(
                source="ashby",
                external_id=str(item["id"]),
                url=item.get("jobUrl") or item.get("applyUrl") or "",
                company=company,
                title=item.get("title") or "",
                location=location,
                is_remote=bool(item.get("isRemote"))
                or is_remote_text(location, workplace, item.get("title")),
                description=item.get("descriptionPlain")
                or item.get("descriptionHtml")
                or "",
                raw_salary_text=salary_text,
                published_at=item.get("publishedAt"),
            )
        )
    return jobs


def fetch_ashby(
    board_name: str,
    company: str,
    client: httpx.Client | None = None,
) -> list[NormalizedJob]:
    """Fetch and normalize jobs from a public Ashby job board."""
    url = (
        f"https://api.ashbyhq.com/posting-api/job-board/{board_name}"
        "?includeCompensation=true"
    )
    return parse_ashby(get_json(url, client=client), company)
