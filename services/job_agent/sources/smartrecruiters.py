from __future__ import annotations

import re
from typing import Any

import httpx

from services.job_agent.schemas import NormalizedJob
from services.job_agent.sources import get_json, is_remote_text, strip_html

_DEFAULT_RELEVANT_TITLE_RE = re.compile(
    r"\b(?:data|ml|machine\s+learning|ai|artificial\s+intelligence|deep\s+learning|"
    r"nlp|llm|computer\s+vision|analytics|analyst|bi|business\s+intelligence|"
    r"scientist|research|quant|mlops|telemetry|iot|predictive|bioinformatics|"
    r"computational|algorithm|intern|internship|fellow|fellowship|apprentice|"
    r"graduate|trainee|residency)\b",
    re.IGNORECASE,
)


def _extract_location(loc: dict[str, Any] | None) -> str:
    if not isinstance(loc, dict):
        return ""
    full = str(loc.get("fullLocation") or "").strip()
    if full:
        return ", ".join(p.strip() for p in full.split(",") if p.strip())
    parts = [str(loc.get(k) or "").strip() for k in ("city", "region", "country")]
    return ", ".join(p for p in parts if p)


def _extract_description(item: dict[str, Any]) -> str:
    sections = (item.get("jobAd") or {}).get("sections") or {}
    if not isinstance(sections, dict):
        return ""
    parts: list[str] = []
    for key in ("companyDescription", "jobDescription", "qualifications", "additionalInformation"):
        sec = sections.get(key) or {}
        if isinstance(sec, dict) and sec.get("text"):
            cleaned = strip_html(str(sec["text"]))
            if cleaned:
                parts.append(cleaned)
    return "\n\n".join(parts)


def _extract_salary(comp: dict[str, Any] | None) -> str | None:
    if not isinstance(comp, dict):
        return None
    low = comp.get("min")
    high = comp.get("max")
    cur = str(comp.get("currency") or "").strip()
    if low is None and high is None:
        return None
    span = f"{low}-{high}" if (low is not None and high is not None and low != high) else str(low or high)
    return f"{cur} {span}".strip()


def parse_smartrecruiters(
    postings: list[dict[str, Any]],
    company: str,
    *,
    slug: str = "",
) -> list[NormalizedJob]:
    """Normalize SmartRecruiters posting payloads (list or detailed postings)."""
    jobs: list[NormalizedJob] = []
    for item in postings:
        ext_id = str(item.get("id") or item.get("uuid") or "").strip()
        if not ext_id:
            continue
        title = str(item.get("name") or "").strip()
        loc_obj = item.get("location") or {}
        location = _extract_location(loc_obj)
        is_rem = bool(loc_obj.get("remote")) if isinstance(loc_obj, dict) else False
        url = str(item.get("postingUrl") or item.get("applyUrl") or "").strip()
        if not url and slug:
            url = f"https://jobs.smartrecruiters.com/{slug}/{ext_id}"
        if not url:
            continue
        jobs.append(
            NormalizedJob(
                source="smartrecruiters",
                external_id=ext_id,
                url=url,
                company=company,
                title=title,
                location=location,
                is_remote=is_rem or is_remote_text(location, title),
                description=_extract_description(item),
                raw_salary_text=_extract_salary(item.get("compensation")),
                published_at=item.get("releasedDate") or None,
            )
        )
    return jobs


def fetch_smartrecruiters(
    slug: str,
    company: str,
    client: httpx.Client | None = None,
    *,
    max_pages: int = 2,
    max_details: int = 25,
    filter_titles: bool = True,
) -> list[NormalizedJob]:
    """Fetch postings from SmartRecruiters, pulling full JD details only for relevant titles."""
    base = f"https://api.smartrecruiters.com/v1/companies/{slug}/postings"
    summary_items: list[dict[str, Any]] = []
    for page in range(max(1, max_pages)):
        offset = page * 100
        payload = get_json(f"{base}?limit=100&offset={offset}", client=client)
        batch = payload.get("content") or []
        if not batch:
            break
        summary_items.extend(batch)
        total = int(payload.get("totalFound") or 0)
        if len(summary_items) >= total or len(batch) < 100:
            break

    detailed: list[dict[str, Any]] = []
    detail_count = 0
    for item in summary_items:
        pid = str(item.get("id") or "").strip()
        title = str(item.get("name") or "")
        if not pid:
            continue
        if filter_titles and not _DEFAULT_RELEVANT_TITLE_RE.search(title):
            continue
        if detail_count < max_details:
            try:
                det = get_json(f"{base}/{pid}", client=client)
                detailed.append(det)
                detail_count += 1
                continue
            except Exception:
                pass
        detailed.append(item)

    return parse_smartrecruiters(detailed, company, slug=slug)
