from __future__ import annotations

import html
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import httpx

from services.job_agent.schemas import NormalizedJob
from services.job_agent.sources import (
    USER_AGENT,
    epoch_to_iso,
    get_bytes,
    get_json,
    is_remote_text,
    parse_rss_date,
    request_json,
    sanitize_rss_xml,
    strip_html,
)

_LOC_IN_DESC_RE = re.compile(r"located\s+in\s+([^.\n,;]+)", re.IGNORECASE)
_SALARY_IN_DESC_RE = re.compile(r"\bsalary\s*:\s*([^\n.]{2,60})", re.IGNORECASE)

_HN_SALARY_RE = re.compile(r"(?:[$€£₦]\s*\d|\b\d{2,3}\s*k\b|\b(?:USD|EUR|GBP|CAD|NGN)\b)", re.IGNORECASE)
_HN_LOC_RE = re.compile(
    r"\b(?:remote|onsite|on-site|hybrid|worldwide|global|anywhere|emea|europe|africa|"
    r"nigeria|lagos|abuja|uk|london|berlin|germany|paris|france|amsterdam|netherlands|"
    r"us|usa|united\s+states|canada|toronto|nyc|new\s+york|sf|san\s+francisco|visa)\b",
    re.IGNORECASE,
)


def _extend_unique(out: list[NormalizedJob], seen: set[str], batch: list[NormalizedJob]) -> None:
    for job in batch:
        if job.external_id not in seen:
            seen.add(job.external_id)
            out.append(job)


def _format_salary_range(
    low: Any,
    high: Any,
    currency: str | None,
    period: str = "annual",
) -> str | None:
    cur = str(currency or "").strip().upper()
    s_min = low if low not in (None, "", 0, "0") else None
    s_max = high if high not in (None, "", 0, "0") else None
    if not cur or (s_min is None and s_max is None):
        return None
    span = f"{s_min}-{s_max}" if (s_min is not None and s_max is not None and s_min != s_max) else str(s_min or s_max)
    clean_period = str(period or "annual").strip().lower() or "annual"
    return f"{cur} {span}/{clean_period}"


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
        salary_text = _format_salary_range(
            item.get("salaryMin") or item.get("annualSalaryMin"),
            item.get("salaryMax") or item.get("annualSalaryMax"),
            item.get("salaryCurrency"),
            str(item.get("salaryPeriod") or "annual"),
        )
        jobs.append(
            NormalizedJob(
                source="jobicy",
                external_id=str(item["id"]),
                url=item["url"],
                company=item.get("companyName") or "",
                title=item.get("jobTitle") or "",
                location=item.get("jobGeo") or "Remote",
                is_remote=True,
                description=strip_html(item.get("jobDescription") or item.get("jobExcerpt") or ""),
                raw_salary_text=salary_text,
                published_at=item.get("pubDate"),
            )
        )
    return jobs


def parse_himalayas(data: dict[str, Any]) -> list[NormalizedJob]:
    """Normalize a Himalayas /jobs/api JSON payload."""
    jobs: list[NormalizedJob] = []
    for item in data.get("jobs", []):
        url = str(item.get("applicationLink") or item.get("guid") or "").strip()
        title = str(item.get("title") or "").strip()
        if not url or not title:
            continue
        ext_id = str(item.get("guid") or url).strip()
        restrictions = [str(x).strip() for x in (item.get("locationRestrictions") or []) if str(x).strip()]
        if not restrictions:
            location = "Remote - Worldwide"
        else:
            joined = ", ".join(restrictions)
            location = joined if "remote" in joined.lower() else f"Remote - {joined}"
        salary_text = _format_salary_range(
            item.get("minSalary"),
            item.get("maxSalary"),
            item.get("currency"),
            str(item.get("salaryPeriod") or "annual"),
        )
        pub_raw = item.get("pubDate")
        pub_iso = epoch_to_iso(pub_raw) or (str(pub_raw) if pub_raw else None)
        jobs.append(
            NormalizedJob(
                source="himalayas",
                external_id=ext_id,
                url=url,
                company=str(item.get("companyName") or "").strip(),
                title=title,
                location=location,
                is_remote=True,
                description=strip_html(item.get("description") or item.get("excerpt") or ""),
                raw_salary_text=salary_text,
                published_at=pub_iso,
            )
        )
    return jobs


def parse_remoteok(data: list[dict[str, Any]]) -> list[NormalizedJob]:
    """Normalize a RemoteOK /api JSON array (skipping legal metadata element)."""
    jobs: list[NormalizedJob] = []
    for item in data:
        if not isinstance(item, dict) or not item.get("position"):
            continue
        ext_id = str(item.get("id") or item.get("slug") or "").strip()
        url = str(item.get("url") or item.get("apply_url") or "").strip()
        if not ext_id or not url:
            continue
        raw_loc = str(item.get("location") or "").strip()
        location = raw_loc or "Remote - Worldwide"
        if "remote" not in location.lower() and not any(
            k in location.lower() for k in ("worldwide", "global", "anywhere")
        ):
            location = f"Remote - {location}"
        salary_text = _format_salary_range(
            item.get("salary_min"),
            item.get("salary_max"),
            "USD",
            "annual",
        )
        jobs.append(
            NormalizedJob(
                source="remoteok",
                external_id=ext_id,
                url=url,
                company=str(item.get("company") or "").strip(),
                title=str(item.get("position") or "").strip(),
                location=location,
                is_remote=True,
                description=strip_html(item.get("description") or ""),
                raw_salary_text=salary_text,
                published_at=item.get("date") or epoch_to_iso(item.get("epoch")),
            )
        )
    return jobs


def parse_workingnomads(data: list[dict[str, Any]]) -> list[NormalizedJob]:
    """Normalize a WorkingNomads exposed_jobs JSON array."""
    jobs: list[NormalizedJob] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        title = str(item.get("title") or "").strip()
        if not url or not title:
            continue
        raw_loc = str(item.get("location") or "").strip()
        if not raw_loc or raw_loc.lower() == "anywhere":
            location = "Remote - Worldwide"
        else:
            location = raw_loc if "remote" in raw_loc.lower() else f"Remote - {raw_loc}"
        jobs.append(
            NormalizedJob(
                source="workingnomads",
                external_id=url,
                url=url,
                company=str(item.get("company_name") or "").strip(),
                title=title,
                location=location,
                is_remote=True,
                description=strip_html(item.get("description") or ""),
                raw_salary_text=None,
                published_at=item.get("pub_date") or None,
            )
        )
    return jobs


def parse_weworkremotely_rss(xml_bytes: bytes | str) -> list[NormalizedJob]:
    """Normalize a WeWorkRemotely RSS 2.0 feed."""
    root = ET.fromstring(sanitize_rss_xml(xml_bytes))
    jobs: list[NormalizedJob] = []
    for item in root.findall(".//item"):
        raw_title = html.unescape((item.findtext("title") or "").strip())
        url = (item.findtext("link") or "").strip()
        if not raw_title or not url:
            continue
        if ": " in raw_title:
            company, title = raw_title.split(": ", 1)
        else:
            company, title = "WeWorkRemotely", raw_title
        region = (item.findtext("region") or "").strip()
        if not region or "anywhere in the world" in region.lower():
            location = "Remote - Worldwide"
        else:
            location = region if "remote" in region.lower() else f"Remote - {region}"
        cat = (item.findtext("category") or "").strip()
        desc = strip_html(item.findtext("description") or "")
        if cat:
            desc = f"[{cat}] {desc}".strip()
        jobs.append(
            NormalizedJob(
                source="weworkremotely",
                external_id=(item.findtext("guid") or url).strip(),
                url=url,
                company=company.strip(),
                title=title.strip(),
                location=location,
                is_remote=True,
                description=desc,
                raw_salary_text=None,
                published_at=parse_rss_date(item.findtext("pubDate")),
            )
        )
    return jobs


def parse_hn_hiring(story_data: dict[str, Any]) -> list[NormalizedJob]:
    """Normalize an Algolia HN 'Who is hiring?' item tree into NormalizedJob records."""
    jobs: list[NormalizedJob] = []
    for child in story_data.get("children") or []:
        if not isinstance(child, dict):
            continue
        raw_html = child.get("text") or ""
        if not raw_html.strip():
            continue
        cid = str(child.get("id") or "").strip()
        if not cid:
            continue

        with_newlines = re.sub(r"<p\s*/?>|<br\s*/?>", "\n", html.unescape(raw_html), flags=re.I)
        lines = [strip_html(ln) for ln in with_newlines.splitlines()]
        lines = [ln for ln in lines if ln]
        if not lines:
            continue

        header = lines[0]
        parts = [p.strip() for p in header.split("|") if p.strip()]
        if len(parts) < 2:
            continue
        company = parts[0][:100]
        title_parts: list[str] = []
        loc_parts: list[str] = []
        salary_parts: list[str] = []
        for seg in parts[1:]:
            if _HN_SALARY_RE.search(seg) and not any(
                k in seg.lower() for k in ("engineer", "scientist", "analyst", "intern", "developer")
            ):
                salary_parts.append(seg)
            elif _HN_LOC_RE.search(seg) and not any(
                k in seg.lower() for k in ("engineer", "scientist", "analyst", "intern", "developer")
            ):
                loc_parts.append(seg)
            else:
                title_parts.append(seg)

        title = " | ".join(title_parts) if title_parts else parts[1]
        location = " | ".join(loc_parts)
        full_desc = "\n".join(lines)
        jobs.append(
            NormalizedJob(
                source="hn_hiring",
                external_id=cid,
                url=f"https://news.ycombinator.com/item?id={cid}",
                company=company,
                title=title[:180],
                location=location,
                is_remote=is_remote_text(location, title, header),
                description=full_desc,
                raw_salary_text=salary_parts[0] if salary_parts else None,
                published_at=child.get("created_at") or None,
            )
        )
    return jobs


def parse_jsearch(data: dict[str, Any]) -> list[NormalizedJob]:
    """Normalize a RapidAPI JSearch (Google for Jobs) response payload."""
    jobs: list[NormalizedJob] = []
    for item in data.get("data") or []:
        ext_id = str(item.get("job_id") or "").strip()
        url = str(item.get("job_apply_link") or item.get("job_google_link") or "").strip()
        title = str(item.get("job_title") or "").strip()
        if not ext_id or not url or not title:
            continue
        loc_parts = [
            str(item.get(k) or "").strip()
            for k in ("job_city", "job_state", "job_country")
            if str(item.get(k) or "").strip()
        ]
        location = ", ".join(loc_parts)
        is_rem = bool(item.get("job_is_remote"))
        if is_rem and "remote" not in location.lower():
            location = f"Remote - {location}" if location else "Remote"
        period_raw = str(item.get("job_salary_period") or "YEAR").strip().lower()
        period_map = {"year": "annual", "month": "monthly", "hour": "hourly"}
        salary_text = _format_salary_range(
            item.get("job_min_salary"),
            item.get("job_max_salary"),
            item.get("job_salary_currency"),
            period_map.get(period_raw, "annual"),
        )
        jobs.append(
            NormalizedJob(
                source="jsearch",
                external_id=ext_id,
                url=url,
                company=str(item.get("employer_name") or "").strip(),
                title=title,
                location=location,
                is_remote=is_rem or is_remote_text(location, title),
                description=strip_html(str(item.get("job_description") or "")),
                raw_salary_text=salary_text,
                published_at=item.get("job_posted_at_datetime_utc") or None,
            )
        )
    return jobs


def parse_jooble(data: dict[str, Any]) -> list[NormalizedJob]:
    """Normalize a Jooble REST API response payload."""
    jobs: list[NormalizedJob] = []
    for item in data.get("jobs") or []:
        url = str(item.get("link") or "").strip()
        title = strip_html(str(item.get("title") or ""))
        if not url or not title:
            continue
        ext_id = str(item.get("id") or url).strip()
        location = str(item.get("location") or "").strip()
        desc = strip_html(str(item.get("snippet") or ""))
        raw_sal = str(item.get("salary") or "").strip() or None
        jobs.append(
            NormalizedJob(
                source="jooble",
                external_id=ext_id,
                url=url,
                company=str(item.get("company") or "").strip(),
                title=title,
                location=location,
                is_remote=is_remote_text(location, title, desc[:300]),
                description=desc,
                raw_salary_text=raw_sal,
                published_at=item.get("updated") or None,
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
        _extend_unique(out, seen, batch)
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
        _extend_unique(out, seen, batch)
    return out


def fetch_arbeitnow(client: httpx.Client | None = None) -> list[NormalizedJob]:
    """Fetch EMEA / visa-sponsored roles from Arbeitnow."""
    return parse_arbeitnow(
        get_json("https://www.arbeitnow.com/api/job-board-api", client=client)
    )


def fetch_himalayas(
    client: httpx.Client | None = None,
    *,
    max_pages: int = 3,
    limit: int = 50,
) -> list[NormalizedJob]:
    """Fetch remote tech/data roles from Himalayas public JSON API."""
    seen: set[str] = set()
    out: list[NormalizedJob] = []
    cursor: str | None = None
    for page in range(max(1, max_pages)):
        url = f"https://himalayas.app/jobs/api?limit={limit}"
        if cursor:
            url += f"&cursor={cursor}"
        elif page > 0:
            url += f"&offset={page * limit}"
        payload = get_json(url, client=client)
        batch = parse_himalayas(payload)
        if not batch:
            break
        _extend_unique(out, seen, batch)
        cursor = payload.get("nextCursor")
        if not cursor and len(payload.get("jobs") or []) < limit:
            break
    return out


def fetch_remoteok(client: httpx.Client | None = None) -> list[NormalizedJob]:
    """Fetch remote roles from RemoteOK public JSON API."""
    data = get_json("https://remoteok.com/api", client=client)
    return parse_remoteok(data if isinstance(data, list) else [])


def fetch_workingnomads(client: httpx.Client | None = None) -> list[NormalizedJob]:
    """Fetch remote roles from WorkingNomads public JSON API."""
    data = get_json("https://www.workingnomads.com/api/exposed_jobs/", client=client)
    return parse_workingnomads(data if isinstance(data, list) else [])


def fetch_weworkremotely(client: httpx.Client | None = None) -> list[NormalizedJob]:
    """Fetch remote roles from WeWorkRemotely RSS feed."""
    return parse_weworkremotely_rss(
        get_bytes("https://weworkremotely.com/remote-jobs.rss", client=client)
    )


def fetch_hn_hiring(client: httpx.Client | None = None) -> list[NormalizedJob]:
    """Fetch the latest Ask HN: Who is hiring? thread via Algolia HN API."""
    search = get_json(
        "https://hn.algolia.com/api/v1/search_by_date?tags=story,author_whoishiring&hitsPerPage=3",
        client=client,
    )
    story_id: str | None = None
    for hit in search.get("hits") or []:
        if "who is hiring" in str(hit.get("title") or "").lower():
            story_id = str(hit.get("objectID") or "").strip() or None
            break
    if not story_id:
        return []
    story_data = get_json(f"https://hn.algolia.com/api/v1/items/{story_id}", client=client)
    return parse_hn_hiring(story_data)


def fetch_jsearch(
    api_key: str,
    *,
    queries: tuple[tuple[str, str, bool], ...] = (
        ("Data Scientist Remote", "us", True),
        ("Machine Learning Engineer Remote", "gb", True),
        ("Machine Learning Intern Remote", "us", True),
    ),
    date_posted: str = "week",
    client: httpx.Client | None = None,
) -> list[NormalizedJob]:
    """Query Google for Jobs via RapidAPI JSearch (requires RAPIDAPI_KEY)."""
    if not api_key.strip():
        return []
    headers = {
        "User-Agent": USER_AGENT,
        "X-RapidAPI-Key": api_key.strip(),
        "X-RapidAPI-Host": "jsearch.p.rapidapi.com",
    }
    seen: set[str] = set()
    out: list[NormalizedJob] = []
    for query_text, country, wfh in queries:
        params: dict[str, Any] = {
            "query": query_text,
            "country": country,
            "date_posted": date_posted,
            "num_pages": 1,
        }
        if wfh:
            params["work_from_home"] = "true"
        payload = request_json(
            "https://jsearch.p.rapidapi.com/search",
            headers=headers,
            params=params,
            client=client,
        )
        _extend_unique(out, seen, parse_jsearch(payload))
    return out


def fetch_jooble(
    api_key: str,
    *,
    searches: tuple[tuple[str, str], ...] = (
        ("data scientist", "Remote"),
        ("machine learning", "Remote"),
    ),
    results_per_page: int = 25,
    client: httpx.Client | None = None,
) -> list[NormalizedJob]:
    """Query Jooble REST API (requires JOOBLE_API_KEY)."""
    if not api_key.strip():
        return []
    url = f"https://jooble.org/api/{api_key.strip()}"
    seen: set[str] = set()
    out: list[NormalizedJob] = []
    for keywords, location in searches:
        payload = request_json(
            url,
            method="POST",
            headers={"User-Agent": USER_AGENT, "Content-Type": "application/json"},
            json_body={
                "keywords": keywords,
                "location": location,
                "page": 1,
                "ResultOnPage": results_per_page,
            },
            client=client,
        )
        _extend_unique(out, seen, parse_jooble(payload))
    return out


def parse_rss_feed(
    xml_bytes: bytes | str,
    *,
    source: str,
    default_location: str = "",
) -> list[NormalizedJob]:
    """Normalize a standard RSS 2.0 job feed into NormalizedJob records."""
    root = ET.fromstring(sanitize_rss_xml(xml_bytes))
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
        desc = strip_html(item.findtext("description") or "")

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
                published_at=parse_rss_date(item.findtext("pubDate")),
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
        get_bytes(url, client=client),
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
