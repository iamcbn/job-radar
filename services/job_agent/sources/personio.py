from __future__ import annotations

import html
import xml.etree.ElementTree as ET

import httpx

from services.job_agent.schemas import NormalizedJob
from services.job_agent.sources import get_bytes, is_remote_text, sanitize_rss_xml, strip_html


def parse_personio(
    xml_bytes: bytes | str,
    company: str,
    *,
    slug: str = "",
) -> list[NormalizedJob]:
    """Normalize a Personio public XML recruiting feed."""
    root = ET.fromstring(sanitize_rss_xml(xml_bytes))
    jobs: list[NormalizedJob] = []
    for pos in root.findall(".//position"):
        ext_id = (pos.findtext("id") or "").strip()
        title = html.unescape((pos.findtext("name") or "").strip())
        if not ext_id or not title:
            continue

        offices: list[str] = []
        primary_office = (pos.findtext("office") or "").strip()
        if primary_office:
            offices.append(primary_office)
        for extra in pos.findall("./additionalOffices/office"):
            val = (extra.text or "").strip()
            if val and val not in offices:
                offices.append(val)
        location = ", ".join(offices)

        desc_raw = pos.findtext("jobDescriptionCombined") or ""
        if not desc_raw:
            parts = [
                el.text or ""
                for el in pos.findall("./jobDescriptions/jobDescription/value")
                if el.text
            ]
            desc_raw = "\n".join(parts)

        url = (pos.findtext("applyUrl") or "").strip()
        if not url and slug:
            url = f"https://{slug}.jobs.personio.de/job/{ext_id}"
        if not url:
            continue

        seniority = (pos.findtext("seniority") or "").strip()
        emp_type = (pos.findtext("employmentType") or "").strip()
        desc = strip_html(desc_raw)
        if emp_type or seniority:
            meta = " | ".join(x for x in (emp_type, seniority) if x)
            desc = f"[{meta}] {desc}".strip()

        jobs.append(
            NormalizedJob(
                source="personio",
                external_id=ext_id,
                url=url,
                company=company,
                title=title,
                location=location,
                is_remote=is_remote_text(location, title, desc[:400]),
                description=desc,
                raw_salary_text=None,
                published_at=(pos.findtext("createdAt") or "").strip() or None,
            )
        )
    return jobs


def fetch_personio(
    slug: str,
    company: str,
    client: httpx.Client | None = None,
    *,
    language: str = "en",
) -> list[NormalizedJob]:
    """Fetch and normalize jobs from a public Personio XML feed."""
    url = f"https://{slug}.jobs.personio.de/xml?language={language}"
    return parse_personio(get_bytes(url, client=client), company, slug=slug)
