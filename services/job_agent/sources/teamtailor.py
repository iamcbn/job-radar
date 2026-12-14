from __future__ import annotations

import html
import xml.etree.ElementTree as ET

import httpx

from services.job_agent.schemas import NormalizedJob
from services.job_agent.sources import (
    get_bytes,
    is_remote_text,
    parse_rss_date,
    sanitize_rss_xml,
    strip_html,
)

_TT_NS = "{https://teamtailor.com/locations}"


def _extract_tt_locations(item: ET.Element) -> str:
    locs: list[str] = []
    for loc in item.findall(f".//{_TT_NS}location"):
        city = (loc.findtext(f"{_TT_NS}city") or "").strip()
        country = (loc.findtext(f"{_TT_NS}country") or "").strip()
        name = (loc.findtext(f"{_TT_NS}name") or "").strip()
        label = ", ".join(p for p in (city, country) if p) or name
        if label and label not in locs:
            locs.append(label)
    return "; ".join(locs)


def parse_teamtailor_rss(xml_bytes: bytes | str, company: str) -> list[NormalizedJob]:
    """Normalize a Teamtailor public /jobs.rss XML feed."""
    root = ET.fromstring(sanitize_rss_xml(xml_bytes))
    jobs: list[NormalizedJob] = []
    for item in root.findall(".//item"):
        title = html.unescape((item.findtext("title") or "").strip())
        url = (item.findtext("link") or "").strip()
        if not title or not url:
            continue
        ext_id = (item.findtext("guid") or url).strip()
        location = _extract_tt_locations(item)
        remote_status = (item.findtext("remoteStatus") or "").strip().lower()
        desc = strip_html(item.findtext("description") or "")
        is_rem = (
            remote_status in {"fully", "remote"}
            or is_remote_text(location, title)
        )
        if remote_status in {"fully", "remote"} and "remote" not in location.lower():
            location = f"Remote ({location})" if location else "Remote"
        jobs.append(
            NormalizedJob(
                source="teamtailor",
                external_id=ext_id,
                url=url,
                company=company,
                title=title,
                location=location,
                is_remote=is_rem,
                description=desc,
                raw_salary_text=None,
                published_at=parse_rss_date(item.findtext("pubDate")),
            )
        )
    return jobs


def fetch_teamtailor(
    slug_or_url: str,
    company: str,
    client: httpx.Client | None = None,
) -> list[NormalizedJob]:
    """Fetch and normalize jobs from a Teamtailor careers RSS feed."""
    raw = slug_or_url.strip()
    if raw.startswith(("https://", "http://")):
        url = raw if raw.endswith(".rss") else f"{raw.rstrip('/')}/jobs.rss"
    else:
        url = f"https://{raw}.teamtailor.com/jobs.rss"
    return parse_teamtailor_rss(get_bytes(url, client=client), company)
