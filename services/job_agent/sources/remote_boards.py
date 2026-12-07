from __future__ import annotations

import html
import html.entities
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import httpx

from services.job_agent.schemas import NormalizedJob
from services.job_agent.sources import USER_AGENT, epoch_to_iso, get_json, is_remote_text

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_XML_ENTITIES = frozenset({"amp", "lt", "gt", "quot", "apos"})
_NAMED_ENTITY_RE = re.compile(r"&([a-zA-Z][a-zA-Z0-9]+);")
_LOC_IN_DESC_RE = re.compile(r"located\s+in\s+([^.\n,;]+)", re.IGNORECASE)
_SALARY_IN_DESC_RE = re.compile(r"\bsalary\s*:\s*([^\n.]{2,60})", re.IGNORECASE)


def _strip_html(raw: str) -> str:
    return " ".join(_HTML_TAG_RE.sub(" ", html.unescape(raw or "")).split())


def _sanitize_rss_xml(xml_bytes: bytes | str) -> str:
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


def parse_remotive(data: dict[str, Any]) -> list[NormalizedJob]:
    """Normalize a Remotive API payload."""
    jobs: list[NormalizedJob] = []
    for item in data.get("jobs", []):
        jobs.append(
            NormalizedJob(
                source="remotive",
                external_id=str(item["id"]),
                url=item["url"],
                company=item.get("company_name") or "",
                title=item.get("title") or "",
                location=item.get("candidate_required_location") or "Remote",
                is_remote=True,
                description=item.get("description") or "",
                raw_salary_text=item.get("salary") or None,
                published_at=item.get("publication_date"),
            )
        )
    return jobs


def parse_arbeitnow(data: dict[str, Any]) -> list[NormalizedJob]:
    """Normalize an Arbeitnow API payload."""
    jobs: list[NormalizedJob] = []
    for item in data.get("data", []):
        location = item.get("location") or ""
        jobs.append(
            NormalizedJob(
                source="arbeitnow",
                external_id=str(item["slug"]),
                url=item["url"],
                company=item.get("company_name") or "",
                title=item.get("title") or "",
                location=location,
                is_remote=bool(item.get("remote")) or is_remote_text(location),
                description=item.get("description") or "",
                raw_salary_text=None,
                published_at=epoch_to_iso(item.get("created_at")),
            )
        )
    return jobs


def parse_jobicy(data: dict[str, Any]) -> list[NormalizedJob]:
    """Normalize a Jobicy v2 API payload."""
    jobs: list[NormalizedJob] = []
    for item in data.get("jobs", []):
        cur = str(item.get("salaryCurrency") or "").strip()
        s_min = item.get("salaryMin") or item.get("annualSalaryMin")
        s_max = item.get("salaryMax") or item.get("annualSalaryMax")
        period = str(item.get("salaryPeriod") or "annual").strip() or "annual"
        salary_text: str | None = None
        if cur and (s_min or s_max):
            span = f"{s_min}-{s_max}" if (s_min and s_max and s_min != s_max) else str(s_min or s_max)
            salary_text = f"{cur} {span}/{period}"
        jobs.append(
            NormalizedJob(
                source="jobicy",
                external_id=str(item["id"]),
                url=item["url"],
                company=item.get("companyName") or "",
                title=item.get("jobTitle") or "",
                location=item.get("jobGeo") or "Remote",
                is_remote=True,
                description=_strip_html(item.get("jobDescription") or item.get("jobExcerpt") or ""),
                raw_salary_text=salary_text,
                published_at=item.get("pubDate"),
            )
        )
    return jobs


def fetch_remotive(
    client: httpx.Client | None = None,
    categories: tuple[str, ...] = ("data", "ai-ml"),
) -> list[NormalizedJob]:
    """Fetch remote roles from Remotive across configured categories, deduplicated by external_id."""
    seen: set[str] = set()
    out: list[NormalizedJob] = []
    for cat in categories:
        batch = parse_remotive(
            get_json(f"https://remotive.com/api/remote-jobs?category={cat}", client=client)
        )
        for job in batch:
            if job.external_id not in seen:
                seen.add(job.external_id)
                out.append(job)
    return out


def fetch_jobicy(
    client: httpx.Client | None = None,
    tags: tuple[str, ...] = ("data-science", "python"),
    count: int = 50,
) -> list[NormalizedJob]:
    """Fetch global remote roles from Jobicy across configured tags, deduplicated by external_id."""
    seen: set[str] = set()
    out: list[NormalizedJob] = []
    capped = max(1, min(100, int(count)))
    for tag in tags:
        batch = parse_jobicy(
            get_json(f"https://jobicy.com/api/v2/remote-jobs?count={capped}&tag={tag}", client=client)
        )
        for job in batch:
            if job.external_id not in seen:
                seen.add(job.external_id)
                out.append(job)
    return out


def fetch_arbeitnow(client: httpx.Client | None = None) -> list[NormalizedJob]:
    """Fetch EMEA / visa-sponsored roles from Arbeitnow."""
    return parse_arbeitnow(
        get_json("https://www.arbeitnow.com/api/job-board-api", client=client)
    )


def _get_bytes(url: str, client: httpx.Client | None = None, retries: int = 3) -> bytes:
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
                if (resp.status_code == 429 or resp.status_code >= 500) and attempt < retries - 1:
                    time.sleep(0.5 * (2**attempt))
                    continue
                resp.raise_for_status()
                return resp.content
            except httpx.TransportError:
                if attempt < retries - 1:
                    time.sleep(0.5 * (2**attempt))
                    continue
                raise
    finally:
        if owns_client:
            http.close()


def _parse_rss_date(raw: str | None) -> str | None:
    if not raw or not raw.strip():
        return None
    try:
        dt = parsedate_to_datetime(raw.strip())
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat()


def parse_rss_feed(
    xml_bytes: bytes | str,
    *,
    source: str,
    default_location: str = "",
) -> list[NormalizedJob]:
    """Normalize a standard RSS 2.0 job feed into NormalizedJob records."""
    root = ET.fromstring(_sanitize_rss_xml(xml_bytes))
    jobs: list[NormalizedJob] = []
    for item in root.findall(".//item"):
        raw_title = html.unescape((item.findtext("title") or "").strip())
        url = (item.findtext("link") or "").strip()
        if not raw_title or not url:
            continue

        if " at " in raw_title:
            title, company = raw_title.rsplit(" at ", 1)
            title = title.strip()
            company = company.strip() or source
        else:
            title, company = raw_title, source

        ext_id = (item.findtext("guid") or url).strip()
        desc = _strip_html(item.findtext("description") or "")

        loc_match = _LOC_IN_DESC_RE.search(desc)
        if loc_match:
            location = loc_match.group(1).strip()
            if default_location and default_location.lower() not in location.lower():
                location = f"{location}, {default_location}"
        else:
            location = default_location

        sal_match = _SALARY_IN_DESC_RE.search(desc)
        raw_salary = sal_match.group(1).strip(" .;-") if sal_match else None

        jobs.append(
            NormalizedJob(
                source=source,
                external_id=ext_id,
                url=url,
                company=company,
                title=title,
                location=location,
                is_remote=is_remote_text(raw_title, location, desc),
                description=desc,
                raw_salary_text=raw_salary or None,
                published_at=_parse_rss_date(item.findtext("pubDate")),
            )
        )
    return jobs


def fetch_rss_feed(
    url: str,
    *,
    source: str,
    default_location: str = "",
    client: httpx.Client | None = None,
) -> list[NormalizedJob]:
    """Fetch and parse a configured RSS 2.0 job feed."""
    return parse_rss_feed(
        _get_bytes(url, client=client),
        source=source,
        default_location=default_location,
    )


def load_path_c_programs(path: Path) -> list[NormalizedJob]:
    """Load curated research fellowships/residencies for Path C."""
    if not path.is_file():
        return []
    items = json.loads(path.read_text(encoding="utf-8"))
    return [
        NormalizedJob(
            source="path_c_fellowship",
            external_id=str(item["external_id"]),
            url=str(item["url"]),
            company=str(item["company"]),
            title=str(item["title"]),
            location=str(item.get("location") or ""),
            is_remote=bool(item.get("is_remote", False)),
            description=str(item.get("description") or ""),
            raw_salary_text=item.get("raw_salary_text"),
            published_at=item.get("published_at"),
        )
        for item in items
    ]
