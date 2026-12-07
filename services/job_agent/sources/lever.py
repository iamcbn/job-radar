from __future__ import annotations

from typing import Any

import httpx

from services.job_agent.schemas import NormalizedJob
from services.job_agent.sources import epoch_to_iso, get_json, is_remote_text


def _format_salary(salary: dict[str, Any] | None) -> str | None:
    if not salary:
        return None
    low, high = salary.get("min"), salary.get("max")
    currency = salary.get("currency") or ""
    if low is None and high is None:
        return None
    return f"{currency} {low or ''}-{high or ''}".strip()


def parse_lever(data: list[dict[str, Any]], company: str) -> list[NormalizedJob]:
    """Normalize a Lever postings API payload."""
    jobs: list[NormalizedJob] = []
    for item in data:
        categories = item.get("categories") or {}
        location = categories.get("location") or ""
        title = item.get("text") or ""
        workplace = (item.get("workplaceType") or "").lower()
        jobs.append(
            NormalizedJob(
                source="lever",
                external_id=str(item["id"]),
                url=item["hostedUrl"],
                company=company,
                title=title,
                location=location,
                is_remote=(workplace == "remote") or is_remote_text(location, title),
                description=item.get("descriptionPlain") or "",
                raw_salary_text=_format_salary(item.get("salaryRange")),
                published_at=epoch_to_iso(item.get("createdAt"), ms=True),
            )
        )
    return jobs


def fetch_lever(
    slug: str,
    company: str,
    client: httpx.Client | None = None,
) -> list[NormalizedJob]:
    """Fetch and normalize jobs from a public Lever board."""
    url = f"https://api.lever.co/v0/postings/{slug}?mode=json"
    return parse_lever(get_json(url, client=client), company)
