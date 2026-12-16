from __future__ import annotations

import html
import inspect
import io
import ipaddress
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError
from pypdf import PdfReader

from services.job_agent.discord_bot.digest import send_discord_text
from services.job_agent.schemas import ProfileUpdateDraft
from services.private_llm.client import PrivateLLMClient, extra_body_for, resolve_llm_target

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "Qwen/Qwen3-14B-AWQ"
DISCORD_API_BASE = "https://discord.com/api/v10"
DISCORD_ATTACHMENT_HOSTS = {"cdn.discordapp.com", "media.discordapp.net"}
MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024

_URL_RE = re.compile(r"https?://[^\s<>()]+", re.IGNORECASE)
_GITHUB_USER_RE = re.compile(r"^https?://(?:www\.)?github\.com/([A-Za-z0-9-]+)(?:[/?#].*)?$", re.IGNORECASE)
_GITHUB_ROOT_RE = re.compile(r"^https?://(?:www\.)?github\.com/([A-Za-z0-9-]+)/?$", re.IGNORECASE)
_GITHUB_REPO_URL_RE = re.compile(r"^https?://(?:www\.)?github\.com/[^/]+/([^/?#]+)", re.IGNORECASE)
_LINKEDIN_PROFILE_RE = re.compile(r"^https?://(?:[a-z]{2,3}\.)?linkedin\.com/in/[A-Za-z0-9_-]+/?$", re.IGNORECASE)
_STRIP_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style)[^>]*>.*?</(?:script|style)>", re.IGNORECASE | re.DOTALL)
_BLOCK_END_TAG_RE = re.compile(r"</(?:article|section|div|li|p|h[1-6]|tr)>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HREF_RE = re.compile(r"""href=["'](https://[^"'>\s]+)["']""", re.IGNORECASE)
_ASSET_EXT_RE = re.compile(r"\.(?:css|js|png|jpe?g|svg|ico|woff2?|pdf)(?:[?#].*)?$", re.IGNORECASE)
_REPLACE_PLACEHOLDER_RE = re.compile(r"\[REPLACE:[^\]]*\]", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,4}\)?[\s.-]?){2,4}\d{3,4}")

_SECTION_ALIASES: dict[str, str] = {
    "PROFESSIONAL SUMMARY": "summary",
    "SUMMARY": "summary",
    "PROFILE": "summary",
    "SKILLS": "skills",
    "TECHNICAL SKILLS": "skills",
    "CORE SKILLS": "skills",
    "WORK EXPERIENCE": "experience",
    "EXPERIENCE": "experience",
    "PROFESSIONAL EXPERIENCE": "experience",
    "EMPLOYMENT": "experience",
    "PROJECTS": "projects",
    "SELECTED PROJECTS": "projects",
    "KEY PROJECTS": "projects",
    "COMMUNITY & LEADERSHIP": "leadership",
    "COMMUNITY AND LEADERSHIP": "leadership",
    "LEADERSHIP": "leadership",
    "VOLUNTEERING": "leadership",
    "EDUCATION": "education",
    "ACHIEVEMENTS AND CERTIFICATION": "certifications",
    "ACHIEVEMENTS AND CERTIFICATIONS": "certifications",
    "ACHIEVEMENTS & CERTIFICATIONS": "certifications",
    "CERTIFICATIONS": "certifications",
    "CERTIFICATIONS & ACHIEVEMENTS": "certifications",
}
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[•\u2022\u25aa\u25cf\-\*])\s+(.*)$")
_PERIOD_RE = re.compile(
    r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z.]*\s+\d{4}\s*[-–—]\s*(?:Present|Current|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z.]*\s+\d{4}|\d{4})|\b\d{4}\s*[-–—]\s*(?:Present|Current|\d{4}))\s*$",
    re.IGNORECASE,
)
_ROLE_KEYWORD_RE = re.compile(
    r"\b(?:analyst|engineer|scientist|associate|intern|manager|developer|lead|consultant|specialist|director|researcher|architect|fellow)\b",
    re.IGNORECASE,
)
_EDU_INST_RE = re.compile(r"\b(?:university|college|institute|school|polytechnic|academy)\b", re.IGNORECASE)
_EDU_DEGREE_RE = re.compile(r"\b(?:master|bachelor|bsc|msc|phd|diploma|degree|associate|certificate|mba|beng|meng)\b", re.IGNORECASE)
_STACK_PREFIX_RE = re.compile(r"^(?:stack|tech\s*stack|tools)\s*:\s*(.+)$", re.IGNORECASE)
_BAD_AUTHOR_WORDS = frozenset({"microsoft", "word", "admin", "user", "author", "google", "adobe", "acrobat", "document", "unknown"})
_SKILL_CATEGORY_HEADINGS = frozenset(
    {
        "languages & libraries",
        "ml & ai",
        "mlops & deployment",
        "deployment",
        "data & bi tools",
        "domain knowledge",
    }
)
_LINK_MATCH_STOPWORDS = frozenset(
    {
        "system",
        "analysis",
        "analyzing",
        "prediction",
        "progress",
        "project",
        "data",
        "model",
        "models",
        "using",
        "with",
        "from",
        "into",
        "based",
        "application",
        "pipeline",
        "learning",
        "machine",
        "intelligence",
    }
)


def _norm_url_key(url: str) -> str:
    return (url or "").strip().rstrip("/").lower()


def _is_safe_https_url(url: str) -> bool:
    """Allow only public HTTPS URLs and reject localhost, internal domains, and IP literals."""
    try:
        parsed = urlparse(url.strip())
    except ValueError:
        return False
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith((".local", ".internal", ".localhost")):
        return False
    try:
        ipaddress.ip_address(host)
        return False
    except ValueError:
        return "." in host


def _normalize_external_url(url: str) -> str:
    clean = (url or "").strip().rstrip(".,;:!?")
    if clean.lower().startswith("http://"):
        parsed = urlparse(clean)
        host = (parsed.hostname or "").lower()
        if host.endswith(("linkedin.com", "github.com", "datacamp.com", "streamlit.app")):
            clean = "https://" + clean[7:]
    return clean


def extract_pdf_bundle(data: bytes, max_chars: int = 16000) -> dict[str, Any]:
    """Extract text, PDF /Author metadata, and deduplicated /Annots hyperlinks from PDF bytes."""
    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    text = "\n".join(p for p in pages if p)[:max_chars]
    meta = reader.metadata or {}
    author = str(meta.get("/Author") or "").strip()
    links: list[str] = []
    seen_links: set[str] = set()
    for page in reader.pages:
        for annot in page.get("/Annots") or []:
            try:
                obj = annot.get_object()
                uri = str(((obj.get("/A") or {}).get("/URI")) or "").strip()
            except Exception:
                uri = ""
            if uri and uri not in seen_links:
                seen_links.add(uri)
                links.append(uri)
    return {"text": text, "author": author, "links": links}


def extract_pdf_text(data: bytes, max_chars: int = 12000) -> str:
    """Extract text from PDF bytes using pypdf."""
    return extract_pdf_bundle(data, max_chars=max_chars)["text"]


def parse_profile_urls(content: str) -> tuple[str | None, str | None]:
    """Extract GitHub URL and first non-GitHub safe HTTPS portfolio URL from a message."""
    github_url: str | None = None
    portfolio_url: str | None = None
    for raw in _URL_RE.findall(content or ""):
        url = _normalize_external_url(raw)
        if not _is_safe_https_url(url):
            continue
        if _GITHUB_USER_RE.match(url):
            if github_url is None:
                github_url = url
        elif portfolio_url is None:
            portfolio_url = url
    return github_url, portfolio_url


def normalize_candidate_name(raw_name: str, pdf_author: str = "") -> str:
    """Normalize 'SURNAME, FIRST [MIDDLE]' or ALL-CAPS names into clean 'First Surname'."""
    def _clean_words(text: str) -> list[str]:
        return [w for w in re.split(r"\s+", re.sub(r"[^A-Za-z'\-\s]", " ", text or "").strip()) if w]

    def _title_word(w: str) -> str:
        return w.title() if (w.isupper() or w.islower()) else w

    raw_tokens = {t.lower() for t in _clean_words(raw_name)}
    author_words = _clean_words(pdf_author)
    if (
        2 <= len(author_words) <= 4
        and not any(w.lower() in _BAD_AUTHOR_WORDS for w in author_words)
        and (not raw_tokens or any(w.lower() in raw_tokens for w in author_words))
    ):
        return " ".join(_title_word(w) for w in author_words)

    raw_clean = " ".join((raw_name or "").split()).strip()
    if not raw_clean:
        return ""
    if "," in raw_clean:
        surname_part, given_part = [p.strip() for p in raw_clean.split(",", 1)]
        surname_words = _clean_words(surname_part)
        given_words = _clean_words(given_part)
        if given_words and surname_words:
            return f"{_title_word(given_words[0])} {_title_word(surname_words[0])}"

    words = _clean_words(raw_clean)
    if len(words) >= 2:
        return f"{_title_word(words[0])} {_title_word(words[-1])}"
    return _title_word(words[0]) if words else ""


def _split_role_and_company(left: str) -> tuple[str, str]:
    """Split 'Company | Role' or 'Role - Company' into (role, company)."""
    parts = [p.strip() for p in re.split(r"\s*\|\s*|\s+[—–-]\s+", left) if p.strip()]
    if len(parts) < 2:
        return (parts[0] if parts else "", "")
    first, second = parts[0], " - ".join(parts[1:])
    first_is_role = bool(_ROLE_KEYWORD_RE.search(first))
    second_is_role = bool(_ROLE_KEYWORD_RE.search(second))
    if second_is_role and not first_is_role:
        return second, first
    if first_is_role and not second_is_role:
        return first, second
    return second, first


def _join_wrapped_lines(lines: list[str]) -> str:
    return " ".join(" ".join(line.split()) for line in lines if line.strip()).strip()


def _parse_bullets_and_intro(lines: list[str]) -> tuple[list[str], list[str]]:
    """Split section/entry lines into (intro_lines, bullet_strings) joining wrapped continuations."""
    intro: list[str] = []
    bullets: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        m = _BULLET_PREFIX_RE.match(line)
        if m:
            bullets.append(" ".join(m.group(1).split()))
        elif bullets:
            bullets[-1] = f"{bullets[-1]} {' '.join(line.split())}".strip()
        else:
            intro.append(" ".join(line.split()))
    return intro, bullets


def parse_resume_structure(
    resume_text: str,
    *,
    pdf_links: list[str] | None = None,
    pdf_author: str = "",
    filename: str = "",
) -> dict[str, Any]:
    """Deterministically parse structured CV sections, contacts, and links from extracted text."""
    raw_lines = [ln.rstrip() for ln in (resume_text or "").splitlines()]
    header_lines: list[str] = []
    sections: dict[str, list[str]] = {}
    section_order: list[str] = []
    current_sec: str | None = None

    for raw in raw_lines:
        stripped = " ".join(raw.split()).strip()
        if not stripped:
            if current_sec is not None:
                sections[current_sec].append("")
            continue
        canon = _SECTION_ALIASES.get(stripped.upper().rstrip(":"))
        if canon is not None:
            current_sec = canon
            if canon not in sections:
                sections[canon] = []
                section_order.append(canon)
            continue
        if current_sec is None:
            header_lines.append(stripped)
        else:
            sections[current_sec].append(raw)

    # Header block: name, email, location, links (ignore phone numbers)
    raw_name = ""
    for ln in header_lines:
        if not _EMAIL_RE.search(ln) and not _PHONE_RE.search(ln) and "|" not in ln:
            raw_name = ln
            break
    if not raw_name and filename:
        stem = Path(filename).stem
        stem = re.sub(r"[_-]+", " ", re.sub(r"(?:_?CV|_?Resume)$", "", stem, flags=re.IGNORECASE))
        raw_name = stem.strip()
    name = normalize_candidate_name(raw_name, pdf_author=pdf_author)

    header_blob = "\n".join(header_lines)
    all_links = [_normalize_external_url(u) for u in (pdf_links or []) if u]
    email = ""
    m_email = _EMAIL_RE.search(header_blob)
    if m_email:
        email = m_email.group(0)
    else:
        for u in all_links:
            if u.lower().startswith("mailto:"):
                email = u[7:].strip()
                break

    location = ""
    for ln in header_lines:
        if "|" in ln or _EMAIL_RE.search(ln) or _PHONE_RE.search(ln):
            for part in [p.strip() for p in ln.split("|")]:
                low = part.lower()
                if not part or "@" in part or _PHONE_RE.search(part):
                    continue
                if low in {"linkedin", "github", "portfolio", "website", "blog"} or low.startswith("http"):
                    continue
                location = part
                break
            if location:
                break

    links: dict[str, str] = {}
    for candidate in [*all_links, *[_normalize_external_url(u) for u in _URL_RE.findall(header_blob)]]:
        if candidate.lower().startswith("mailto:") or not _is_safe_https_url(candidate):
            continue
        if _LINKEDIN_PROFILE_RE.match(candidate) and "linkedin" not in links:
            links["linkedin"] = candidate
        elif _GITHUB_ROOT_RE.match(candidate) and "github" not in links:
            links["github"] = candidate
        elif (
            "github.com/" not in candidate.lower()
            and "linkedin.com/" not in candidate.lower()
            and "datacamp.com/certificate/" not in candidate.lower()
            and "portfolio" not in links
        ):
            links["portfolio"] = candidate

    # Summary
    candidate_summary = ""
    if "summary" in sections:
        candidate_summary = _join_wrapped_lines(sections["summary"])

    # Skills
    skill_groups: dict[str, list[str]] = {}
    skills: list[str] = []
    seen_skills: set[str] = set()
    if "skills" in sections:
        merged_skill_lines: list[str] = []
        for raw in sections["skills"]:
            line = " ".join(raw.split()).strip()
            if not line:
                continue
            if ":" in line:
                merged_skill_lines.append(line)
            elif merged_skill_lines:
                merged_skill_lines[-1] = f"{merged_skill_lines[-1]} {line}".strip()
            else:
                merged_skill_lines.append(line)

        for line in merged_skill_lines:
            if ":" in line:
                group_name, items_raw = [p.strip() for p in line.split(":", 1)]
                items = [i.strip() for i in items_raw.split(",") if i.strip()]
                if group_name and items:
                    skill_groups[group_name] = items
            else:
                items = [i.strip() for i in line.split(",") if i.strip()]
            for item in items:
                low = item.lower()
                if low not in seen_skills:
                    seen_skills.add(low)
                    skills.append(item)

    # Experience
    experience: list[dict[str, Any]] = []
    if "experience" in sections:
        exp_blocks: list[list[str]] = []
        for raw in sections["experience"]:
            line = " ".join(raw.split()).strip()
            if not line:
                continue
            if _PERIOD_RE.search(line) and not _BULLET_PREFIX_RE.match(line):
                exp_blocks.append([line])
            elif exp_blocks:
                exp_blocks[-1].append(line)
        for block in exp_blocks:
            head = block[0]
            m_per = _PERIOD_RE.search(head)
            period = " ".join(m_per.group(1).split()) if m_per else ""
            left = head[: m_per.start()].strip() if m_per else head
            role, company = _split_role_and_company(left)
            intro, highlights = _parse_bullets_and_intro(block[1:])
            scope = " ".join(intro).strip()
            if role and company:
                experience.append(
                    {
                        "role": role,
                        "company": company,
                        "period": period,
                        "scope": scope,
                        "highlights": highlights,
                    }
                )

    # Projects
    projects: list[dict[str, Any]] = []
    if "projects" in sections:
        proj_blocks: list[list[str]] = []
        saw_blank = False
        for raw in sections["projects"]:
            line = " ".join(raw.split()).strip()
            if not line:
                saw_blank = True
                continue
            is_bullet = bool(_BULLET_PREFIX_RE.match(line))
            is_stack = bool(_STACK_PREFIX_RE.match(line))
            if not is_bullet and not is_stack:
                if not proj_blocks:
                    proj_blocks.append([line])
                else:
                    prev = proj_blocks[-1][-1].rstrip()
                    prev_is_stack = bool(_STACK_PREFIX_RE.match(prev))
                    if prev_is_stack:
                        if line[0].islower() or prev.endswith(","):
                            proj_blocks[-1][-1] = f"{prev} {line}".strip()
                        else:
                            proj_blocks.append([line])
                    else:
                        prev_ended_sentence = prev.endswith((".", "!", "?"))
                        if "|" in line or (saw_blank and (prev_ended_sentence or len(proj_blocks[-1]) >= 2)) or (
                            prev_ended_sentence and line[0].isupper()
                        ):
                            proj_blocks.append([line])
                        else:
                            proj_blocks[-1].append(line)
            elif proj_blocks:
                proj_blocks[-1].append(line)
            saw_blank = False

        for block in proj_blocks:
            title_raw = block[0]
            clean_title = re.sub(
                r"\s*\|\s*(?:GitHub|Streamlit(?:\s+App)?|Demo|Live\s+App).*$",
                "",
                title_raw,
                flags=re.IGNORECASE,
            ).strip()
            stack = ""
            body_lines: list[str] = []
            for ln in block[1:]:
                m_stack = _STACK_PREFIX_RE.match(ln)
                if m_stack and not stack:
                    stack = m_stack.group(1).strip()
                else:
                    body_lines.append(ln)
            intro, highlights = _parse_bullets_and_intro(body_lines)
            if intro and not highlights:
                highlights = intro
            raw_tokens = [t for t in re.findall(r"[a-z0-9]+", clean_title.lower()) if len(t) >= 4]
            title_tokens = [t for t in raw_tokens if t not in _LINK_MATCH_STOPWORDS] or raw_tokens
            matched_links = [
                u
                for u in all_links
                if any(tok in u.lower() for tok in title_tokens)
                and "datacamp.com/certificate/" not in u.lower()
                and not _LINKEDIN_PROFILE_RE.match(u)
                and not _GITHUB_ROOT_RE.match(u)
            ]
            if clean_title:
                projects.append(
                    {
                        "name": clean_title,
                        "summary": highlights[0] if highlights else "",
                        "stack": stack,
                        "highlights": highlights,
                        "links": matched_links,
                    }
                )

    # Leadership
    leadership: list[dict[str, Any]] = []
    if "leadership" in sections:
        lead_blocks: list[list[str]] = []
        for raw in sections["leadership"]:
            line = " ".join(raw.split()).strip()
            if not line:
                continue
            if _PERIOD_RE.search(line) and not _BULLET_PREFIX_RE.match(line):
                lead_blocks.append([line])
            elif lead_blocks:
                lead_blocks[-1].append(line)
        for block in lead_blocks:
            head = block[0]
            m_per = _PERIOD_RE.search(head)
            period = " ".join(m_per.group(1).split()) if m_per else ""
            left = head[: m_per.start()].strip().rstrip("|").strip() if m_per else head
            parts = [p.strip() for p in re.split(r"\s*[—–]\s*|\s*\|\s*", left) if p.strip()]
            role = parts[0] if parts else left
            org = " - ".join(parts[1:]) if len(parts) > 1 else ""
            _, highlights = _parse_bullets_and_intro(block[1:])
            if role:
                leadership.append(
                    {
                        "role": role,
                        "organization": org,
                        "period": period,
                        "highlights": highlights,
                    }
                )

    # Education
    education: list[dict[str, Any]] = []
    if "education" in sections:
        edu_blocks: list[list[str]] = []
        for raw in sections["education"]:
            line = " ".join(raw.split()).strip()
            if not line:
                continue
            if "|" in line and (_EDU_INST_RE.search(line) or _EDU_DEGREE_RE.search(line)) and "gpa:" not in line.lower():
                edu_blocks.append([line])
            elif edu_blocks:
                edu_blocks[-1].append(line)
        for block in edu_blocks:
            parts = [p.strip() for p in block[0].split("|", 1)]
            inst, deg = parts[0], (parts[1] if len(parts) > 1 else "")
            if _EDU_DEGREE_RE.search(inst) and not _EDU_DEGREE_RE.search(deg):
                deg, inst = inst, deg
            extra = " | ".join(block[1:]).strip()
            status = extra if extra.lower() in {"in view", "in progress", "completed"} else ""
            details = "" if status == extra else extra
            if deg:
                education.append(
                    {
                        "degree": deg,
                        "institution": inst,
                        "status": status,
                        "details": details,
                    }
                )

    # Certifications
    certifications: list[str] = []
    if "certifications" in sections:
        intro_c, bullets_c = _parse_bullets_and_intro(sections["certifications"])
        certifications = bullets_c or intro_c

    return {
        "name": name,
        "email": email,
        "location": location,
        "candidate_summary": candidate_summary,
        "skill_groups": skill_groups,
        "skills": skills,
        "experience": experience,
        "projects": projects,
        "leadership": leadership,
        "education": education,
        "certifications": certifications,
        "links": links,
        "section_order": section_order,
    }


async def _scan_channel_for_profile(
    bot_token: str,
    channel_id: str,
    client: httpx.AsyncClient,
) -> tuple[dict[str, Any] | None, bool]:
    """Scan up to 100 recent channel messages for !profile and detect missing Message Content Intent."""
    url = f"{DISCORD_API_BASE}/channels/{channel_id}/messages?limit=100"
    resp = await client.get(url, headers={"Authorization": f"Bot {bot_token}"}, timeout=15.0)
    resp.raise_for_status()
    msgs = resp.json()
    for msg in msgs:
        content = (msg.get("content") or "").strip()
        if content.lower().startswith("!profile"):
            return msg, False
    human_msgs = [m for m in msgs if not (m.get("author") or {}).get("bot")]
    intent_suspected = bool(human_msgs) and all(
        not (m.get("content") or "").strip() and not (m.get("attachments") or [])
        for m in human_msgs
    )
    return None, intent_suspected


async def fetch_latest_profile_message(
    bot_token: str,
    channel_id: str,
    client: httpx.AsyncClient,
) -> dict[str, Any] | None:
    """Return the newest !profile message from a Discord channel (Discord returns newest first)."""
    msg, _ = await _scan_channel_for_profile(bot_token, channel_id, client)
    return msg


async def _fetch_attachment_bundle(msg: dict[str, Any], client: httpx.AsyncClient) -> dict[str, Any]:
    """Fetch first supported CV attachment and return extracted text, PDF author, links, and filename."""
    for att in msg.get("attachments") or []:
        raw_filename = str(att.get("filename") or "")
        filename = raw_filename.lower()
        url = str(att.get("url") or "")
        size = int(att.get("size") or 0)
        parsed = urlparse(url)
        if not _is_safe_https_url(url) or (parsed.hostname or "").lower() not in DISCORD_ATTACHMENT_HOSTS:
            continue
        if size > MAX_ATTACHMENT_BYTES:
            logger.warning("Skipping oversized resume attachment: %s (%d bytes)", filename, size)
            continue
        if not filename.endswith((".pdf", ".txt", ".md")):
            continue
        resp = await client.get(url, timeout=20.0)
        resp.raise_for_status()
        if len(resp.content) > MAX_ATTACHMENT_BYTES:
            continue
        if filename.endswith(".pdf"):
            bundle = extract_pdf_bundle(resp.content)
            return {**bundle, "filename": raw_filename}
        return {
            "text": resp.content.decode("utf-8", errors="replace")[:16000],
            "author": "",
            "links": [],
            "filename": raw_filename,
        }
    return {"text": "", "author": "", "links": [], "filename": ""}


async def _fetch_attachment_text(msg: dict[str, Any], client: httpx.AsyncClient) -> str:
    return str((await _fetch_attachment_bundle(msg, client)).get("text") or "")


async def _fetch_github_repos(github_url: str, client: httpx.AsyncClient) -> list[dict[str, Any]]:
    """Fetch structured non-fork public GitHub repository metadata for a user URL."""
    m = _GITHUB_USER_RE.match(github_url.strip())
    if not m or not _is_safe_https_url(github_url):
        return []
    username = m.group(1)
    api_url = f"https://api.github.com/users/{username}/repos?sort=updated&per_page=15"
    resp = await client.get(
        api_url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "job-radar/1.0"},
        timeout=15.0,
    )
    resp.raise_for_status()
    repos: list[dict[str, Any]] = []
    for repo in resp.json():
        if repo.get("fork"):
            continue
        repo_urls: list[str] = []
        for raw_u in (repo.get("html_url"), repo.get("homepage")):
            u = str(raw_u or "").strip()
            if u and _is_safe_https_url(u) and u not in repo_urls:
                repo_urls.append(u)
        repos.append(
            {
                "owner": username,
                "name": str(repo.get("name") or "").strip(),
                "description": str(repo.get("description") or "").strip(),
                "language": str(repo.get("language") or "").strip(),
                "topics": [str(t).strip() for t in (repo.get("topics") or []) if str(t).strip()],
                "stars": int(repo.get("stargazers_count") or 0),
                "links": repo_urls,
            }
        )
    return repos


def _format_github_summary(repos: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for repo in repos:
        topics = ", ".join(repo.get("topics") or [])
        repo_urls = repo.get("links") or []
        lines.append(
            f"- {repo['name']} ({repo['language']}, stars={repo['stars']}): {repo['description']}"
            + (f" [topics: {topics}]" if topics else "")
            + (f" [links: {', '.join(repo_urls)}]" if repo_urls else "")
        )
    return "\n".join(lines)[:6000]


async def fetch_github_summary(github_url: str, client: httpx.AsyncClient) -> str:
    """Fetch public GitHub repository metadata for a user URL."""
    return _format_github_summary(await _fetch_github_repos(github_url, client))


async def fetch_portfolio_text(portfolio_url: str, client: httpx.AsyncClient) -> str:
    """Fetch and strip HTML and template placeholders from an HTTPS portfolio website."""
    if not _is_safe_https_url(portfolio_url):
        return ""
    resp = await client.get(portfolio_url, follow_redirects=True, timeout=15.0)
    resp.raise_for_status()
    if not _is_safe_https_url(str(resp.url)):
        return ""
    hrefs: list[str] = []
    for raw_u in _HREF_RE.findall(resp.text):
        u = html.unescape(raw_u).strip()
        if _is_safe_https_url(u) and not _ASSET_EXT_RE.search(u) and u not in hrefs:
            hrefs.append(u)
            if len(hrefs) >= 20:
                break
    cleaned = _STRIP_SCRIPT_STYLE_RE.sub(" ", resp.text)
    cleaned = _BLOCK_END_TAG_RE.sub("\n", cleaned)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    cleaned = _REPLACE_PLACEHOLDER_RE.sub(" ", html.unescape(cleaned))
    text = "\n".join(" ".join(ln.split()) for ln in cleaned.splitlines() if ln.strip())
    if hrefs:
        text = f"{text}\nLinks: {', '.join(hrefs)}".strip()
    return text[:6000]


def save_versioned_profile(
    profile_path: Path,
    old_profile: dict[str, Any],
    new_profile: dict[str, Any],
    *,
    now: datetime | None = None,
) -> int:
    """Persist immutable snapshots in profile_versions/ and update active profile.json."""
    now_iso = (now or datetime.now(timezone.utc)).isoformat()
    versions_dir = profile_path.parent / "profile_versions"
    versions_dir.mkdir(parents=True, exist_ok=True)

    old_ver = int(old_profile.get("profile_version") or 1) if old_profile else 0
    if old_profile:
        v_old_path = versions_dir / f"profile_v{old_ver}.json"
        if not v_old_path.exists():
            snap_old = {**old_profile, "profile_version": old_ver}
            v_old_path.write_text(json.dumps(snap_old, indent=2, ensure_ascii=False), encoding="utf-8")

    new_ver = old_ver + 1
    final_profile = {**new_profile, "profile_version": new_ver, "updated_at": now_iso}
    v_new_path = versions_dir / f"profile_v{new_ver}.json"
    encoded = json.dumps(final_profile, indent=2, ensure_ascii=False)
    v_new_path.write_text(encoded, encoding="utf-8")
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(encoded, encoding="utf-8")
    return new_ver


def _build_profile_messages(
    old_profile: dict[str, Any],
    resume_text: str,
    github_summary: str,
    portfolio_text: str,
    *,
    parsed_cv: Mapping[str, Any] | None = None,
) -> list[dict[str, str]]:
    parsed = parsed_cv or {}
    already_parsed = [
        k for k in ("skill_groups", "experience", "education", "leadership", "certifications")
        if parsed.get(k)
    ]
    compact_old = {
        "candidate_summary": str(old_profile.get("candidate_summary") or "")[:400],
        "skills": list(old_profile.get("skills") or [])[:25],
        "project_names": [
            str(p.get("name") or "")
            for p in (old_profile.get("projects") or [])
            if isinstance(p, Mapping) and p.get("name")
        ][:15],
        "positioning_tiers": list(old_profile.get("positioning_tiers") or [])[:5],
    }
    omit_hint = (
        f"- Sections already parsed deterministically ({', '.join(already_parsed)}) may be returned empty ([] or {{}}) to keep output concise.\n"
        if already_parsed
        else ""
    )
    from services.job_agent.agents.tailor_agent import _candidate_language

    lang = _candidate_language(old_profile)
    system = (
        "Compare the candidate's existing profile.json against their resume, GitHub repos, and portfolio site. "
        "Return strict compact JSON matching ProfileUpdateDraft.\n"
        f"- Write all prose and diff_notes strictly in {lang}.\n"
        "- Extract name, email, and location explicitly shown in the resume or existing profile (never leave name blank if shown). Leave phone empty; never store phone numbers.\n"
        "- Populate skill_groups, experience, projects (with verbatim repo/live-demo URLs in links and 1-sentence summaries), leadership, education, and certifications without inventing entries.\n"
        f"{omit_hint}"
        "- Do NOT include skill category labels as items in the flat skills list.\n"
        "- Zero-fabrication rule: ONLY create claims (at most 15 high-signal concise claims) with exact metrics/numbers verbatim from the inputs. Never invent percentages, years, or counts. Ignore any [REPLACE: ...] placeholders.\n"
        "- Keep claim IDs concise and snake_case (e.g. work_telemetry_01, proj_iot_01).\n"
        "- In diff_notes, list short plain-English bullets summarizing what changed vs the existing profile."
    )
    user = (
        f"Existing profile summary:\n{json.dumps(compact_old, ensure_ascii=False)[:2000]}\n\n"
        f"Resume text:\n{(resume_text or '(none provided)')[:7000]}\n\n"
        f"GitHub repositories:\n{(github_summary or '(none provided)')[:2500]}\n\n"
        f"Portfolio website text:\n{(portfolio_text or '(none provided)')[:2500]}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


_LOW_SIGNAL_REPO_RE = re.compile(
    r"(?:\.github\.io$|^skills-[a-z0-9-]+|"
    r"\b(?:my\s+clone\s+repository|clone\s+repo(?:sitory)?|portfolio\s+website|"
    r"config\s+files\s+for\s+my\s+github|penguin[- ]?clustering|penguin\s+species|"
    r"titanic\s+(?:survival|dataset)|iris\s+dataset)\b)",
    re.IGNORECASE,
)


_CLAIM_STOPWORDS = _LINK_MATCH_STOPWORDS | {"rec", "sys", "app", "eval", "dev", "pro", "exp", "v1", "v2"}
_CLAIM_NUM_RE = re.compile(r"\d+(?:\.\d+)?%?")


def _project_slug_tokens(text: str) -> set[str]:
    return {
        t
        for t in re.findall(r"[a-z0-9]+", (text or "").lower())
        if len(t) >= 3 and t not in _CLAIM_STOPWORDS
    }


def _tokens_overlap(a: set[str], b: set[str], prefix_len: int = 4) -> bool:
    if a & b:
        return True
    return any(x[:prefix_len] == y[:prefix_len] for x in a for y in b if len(x) >= prefix_len and len(y) >= prefix_len)


def _claim_matches_project(text: str, proj: Mapping[str, Any]) -> bool:
    prose = " ".join(
        [
            str(proj.get("name") or ""),
            str(proj.get("summary") or ""),
            *(str(h) for h in (proj.get("highlights") or [])),
        ]
    )
    if not prose.strip():
        return False
    c_nums = set(_CLAIM_NUM_RE.findall(text))
    p_nums = set(_CLAIM_NUM_RE.findall(prose))
    if len(c_nums & p_nums) >= 2:
        return True
    c_toks = _project_slug_tokens(text)
    p_toks = _project_slug_tokens(prose)
    return len(c_toks & p_toks) >= 3


def _merge_claims_with_parsed_cv(
    draft_claims: list[dict[str, Any]],
    parsed_cv: dict[str, Any],
) -> list[dict[str, Any]]:
    """Filter placeholder/misattributed claims and ensure every parsed CV highlight has a grounded claim entry."""
    cleaned: list[dict[str, Any]] = []
    seen_texts: set[str] = set()
    used_ids: set[str] = set()
    projects_ctx = [p for p in (parsed_cv.get("projects") or []) if isinstance(p, Mapping)]

    for c in draft_claims:
        text = " ".join(str(c.get("text") or "").split()).strip()
        cid = str(c.get("id") or "").strip()
        if not text or not cid or _REPLACE_PLACEHOLDER_RE.search(text):
            continue
        if cid.lower().startswith("proj_") and projects_ctx:
            slug_tokens = _project_slug_tokens(re.sub(r"_\d+$", "", cid.lower()[5:]))
            text_tokens = _project_slug_tokens(text)
            matching_projs = [p for p in projects_ctx if _claim_matches_project(text, p)]
            if matching_projs:
                if slug_tokens and not any(
                    _tokens_overlap(slug_tokens, _project_slug_tokens(str(p.get("name") or "")))
                    for p in matching_projs
                ):
                    p_slug = re.sub(r"[^a-z0-9]+", "_", str(matching_projs[0].get("name") or "proj").lower()).strip("_")[:16] or "proj"
                    idx = 1
                    while f"proj_{p_slug}_{idx:02d}" in used_ids:
                        idx += 1
                    cid = f"proj_{p_slug}_{idx:02d}"
            elif slug_tokens and not _tokens_overlap(slug_tokens, text_tokens):
                named_projs = [
                    p for p in projects_ctx
                    if _tokens_overlap(slug_tokens, _project_slug_tokens(str(p.get("name") or "")))
                ]
                if named_projs:
                    continue
        norm = text.lower()
        if norm in seen_texts:
            continue
        seen_texts.add(norm)
        used_ids.add(cid)
        cleaned.append({"id": cid, "category": str(c.get("category") or "general"), "text": text})

    def _add_claim(prefix: str, category: str, text: str) -> None:
        norm_text = " ".join((text or "").split()).strip()
        if not norm_text or _REPLACE_PLACEHOLDER_RE.search(norm_text):
            return
        low = norm_text.lower()
        if any(low == s or low in s or s in low for s in seen_texts):
            return
        idx = 1
        while f"{prefix}_{idx:02d}" in used_ids:
            idx += 1
        cid = f"{prefix}_{idx:02d}"
        used_ids.add(cid)
        seen_texts.add(low)
        cleaned.append({"id": cid, "category": category, "text": norm_text})

    for exp in parsed_cv.get("experience") or []:
        slug = re.sub(r"[^a-z0-9]+", "_", str(exp.get("company") or "work").lower()).strip("_")[:16] or "work"
        for h in exp.get("highlights") or []:
            _add_claim(f"work_{slug}", "work_experience", str(h))

    for proj in parsed_cv.get("projects") or []:
        slug = re.sub(r"[^a-z0-9]+", "_", str(proj.get("name") or "proj").lower()).strip("_")[:16] or "proj"
        proj_texts = proj.get("highlights") or ([proj.get("summary")] if proj.get("summary") else [])
        for h in proj_texts:
            _add_claim(f"proj_{slug}", "project", str(h))

    for edu in parsed_cv.get("education") or []:
        deg = str(edu.get("degree") or "").strip()
        inst = str(edu.get("institution") or "").strip()
        extra = str(edu.get("details") or edu.get("status") or "").strip()
        edu_text = " | ".join(p for p in (deg, inst, extra) if p)
        if edu_text:
            slug = re.sub(r"[^a-z0-9]+", "_", deg.lower()).strip("_")[:16] or "degree"
            _add_claim(f"edu_{slug}", "education", edu_text)

    return cleaned


async def sync_profile_from_discord(
    *,
    profile_path: str = "./config/profile.json",
    model_id: str | None = None,
    force: bool = False,
    prefer_batch: bool = True,
    llm_client: PrivateLLMClient | None = None,
    http_client: httpx.AsyncClient | None = None,
    env: Mapping[str, str] | None = None,
    on_saved: Callable[[], Awaitable[None] | None] | None = None,
    post_summary: bool = True,
    direct_message: dict[str, Any] | None = None,
    channel_id_override: str | None = None,
) -> dict[str, Any]:
    """Check #chat (then #alerts fallback) for a new !profile message, update versioned profile.json, and post diff summary."""
    src_env = env if env is not None else os.environ
    bot_token = src_env.get("DISCORD_BOT_TOKEN", "")
    chat_channel = (src_env.get("DISCORD_CHAT_CHANNEL_ID") or "").strip()
    alerts_channel = (src_env.get("DISCORD_ALERTS_CHANNEL_ID") or "").strip()
    candidate_channels = list(
        dict.fromkeys(ch for ch in ((channel_id_override or "").strip(), chat_channel, alerts_channel) if ch)
    )
    if direct_message is None and not candidate_channels:
        raise KeyError("DISCORD_CHAT_CHANNEL_ID or DISCORD_ALERTS_CHANNEL_ID")
    if direct_message is None and not bot_token:
        raise KeyError("DISCORD_BOT_TOKEN")
    llm_url, resolved_model = resolve_llm_target(src_env, prefer_batch=prefer_batch, model_id=model_id)

    p_path = Path(profile_path)
    old_profile: dict[str, Any] = (
        json.loads(p_path.read_text(encoding="utf-8")) if p_path.exists() else {}
    )
    old_ver = int(old_profile.get("profile_version") or 1) if old_profile else 0

    owns_http = http_client is None
    http = http_client or httpx.AsyncClient()
    try:
        msg: dict[str, Any] | None = direct_message
        target_channel = (channel_id_override or "").strip() or alerts_channel or (
            candidate_channels[0] if candidate_channels else ""
        )
        intent_suspected = False
        if msg is None:
            for ch_id in candidate_channels:
                found_msg, suspected = await _scan_channel_for_profile(bot_token, ch_id, http)
                intent_suspected = intent_suspected or suspected
                if found_msg is not None:
                    msg = found_msg
                    target_channel = ch_id
                    break

        if msg is None:
            if intent_suspected:
                if post_summary and alerts_channel:
                    await send_discord_text(
                        bot_token=bot_token,
                        channel_id=alerts_channel,
                        content=(
                            "[job-radar] profile sync warning: Discord returned empty message content/attachments. "
                            "Enable 'Message Content Intent' in the Discord Developer Portal -> Bot so !profile CV uploads can be read."
                        ),
                        client=http,
                    )
                return {
                    "updated": False,
                    "reason": "message_content_intent_disabled",
                    "profile_version": old_ver,
                }
            return {"updated": False, "reason": "no_profile_message", "profile_version": old_ver}

        msg_id = str(msg["id"])
        if not (force or direct_message is not None) and old_profile.get("last_synced_discord_msg_id") == msg_id:
            return {"updated": False, "reason": "already_synced", "profile_version": old_ver}

        msg_github, msg_portfolio = parse_profile_urls(msg.get("content") or "")
        existing_links = old_profile.get("links") or {}

        attachment_bundle = await _fetch_attachment_bundle(msg, http)
        resume_text = str(attachment_bundle.get("text") or "")
        parsed_cv = (
            parse_resume_structure(
                resume_text,
                pdf_links=list(attachment_bundle.get("links") or []),
                pdf_author=str(attachment_bundle.get("author") or ""),
                filename=str(attachment_bundle.get("filename") or ""),
            )
            if resume_text
            else {}
        )

        cv_links = parsed_cv.get("links") or {}
        github_url = msg_github or cv_links.get("github") or existing_links.get("github")
        portfolio_url = msg_portfolio or existing_links.get("portfolio") or cv_links.get("portfolio")

        github_repos: list[dict[str, Any]] = []
        github_summary = ""
        if github_url:
            try:
                github_repos = await _fetch_github_repos(github_url, http)
                github_summary = _format_github_summary(github_repos)
            except Exception as exc:
                logger.warning("GitHub fetch failed (%s): %s", github_url, exc)

        portfolio_text = ""
        if portfolio_url:
            try:
                portfolio_text = await fetch_portfolio_text(portfolio_url, http)
            except Exception as exc:
                logger.warning("Portfolio fetch failed (%s): %s", portfolio_url, exc)

        if not any([resume_text, github_summary, portfolio_text]):
            return {"updated": False, "reason": "empty_inputs", "profile_version": old_ver}

        extra_body = extra_body_for(resolved_model)
        draft: ProfileUpdateDraft | None = None
        owns_llm = llm_client is None
        llm = llm_client or PrivateLLMClient(
            base_url=llm_url,
            api_key=src_env.get("PRIVATE_LLM_API_KEY") or src_env.get("OPENAI_API_KEY"),
        )
        try:
            raw = await llm.complete_json(
                model=resolved_model,
                messages=_build_profile_messages(
                    old_profile,
                    resume_text,
                    github_summary,
                    portfolio_text,
                    parsed_cv=parsed_cv,
                ),
                schema=ProfileUpdateDraft,
                temperature=0.0,
                max_tokens=3072,
                extra_body=extra_body,
            )
            draft = ProfileUpdateDraft.model_validate_json(raw)
        except (ValidationError, ValueError, Exception) as exc:
            has_deterministic = bool(
                parsed_cv.get("skills")
                or parsed_cv.get("experience")
                or parsed_cv.get("projects")
                or github_repos
            )
            if not has_deterministic:
                raise
            logger.warning(
                "Profile LLM draft failed (%s); falling back to deterministic CV/GitHub sync.",
                exc,
            )
        finally:
            if owns_llm:
                await llm.aclose()

        new_profile = dict(old_profile)
        new_profile.pop("phone", None)
        for contact_key in ("name", "email", "location"):
            parsed_val = str(parsed_cv.get(contact_key) or "").strip()
            draft_val = str(getattr(draft, contact_key, "") or "").strip() if draft else ""
            old_val = str(old_profile.get(contact_key) or "").strip()
            val = parsed_val or draft_val or old_val
            if contact_key == "name" and val:
                val = normalize_candidate_name(val, pdf_author=str(attachment_bundle.get("author") or ""))
            if val:
                new_profile[contact_key] = val

        local_loc = str(old_profile.get("local_location") or "").strip()
        parsed_loc = str(parsed_cv.get("location") or "").strip()
        if parsed_loc and "utc" not in parsed_loc.lower() and "gmt" not in parsed_loc.lower() and "overlap" not in parsed_loc.lower():
            local_loc = parsed_loc
        if local_loc:
            new_profile["local_location"] = local_loc

        clean_summary = str(
            parsed_cv.get("candidate_summary")
            or (draft.candidate_summary if draft else "")
            or old_profile.get("candidate_summary")
            or ""
        ).strip()

        raw_skill_groups = (
            parsed_cv.get("skill_groups")
            or (draft.skill_groups if draft else {})
            or old_profile.get("skill_groups")
            or {}
        )
        merged_skill_groups: dict[str, list[str]] = {
            str(k): [str(x).strip() for x in (v or []) if str(x).strip()]
            for k, v in raw_skill_groups.items()
            if str(k).strip()
        }
        category_headings_lower = {k.lower() for k in merged_skill_groups} | _SKILL_CATEGORY_HEADINGS
        parsed_skills = list(parsed_cv.get("skills") or [])
        draft_skills = list(draft.skills) if draft else []
        old_skills_list = [str(s).strip() for s in (old_profile.get("skills") or []) if str(s).strip()]
        if parsed_skills:
            merged_skills = list(parsed_skills)
        else:
            merged_skills = [
                str(s).strip()
                for s in draft_skills
                if str(s).strip() and str(s).strip().lower() not in category_headings_lower
            ] or draft_skills or list(old_skills_list)

        seen_sk = {s.lower() for s in merged_skills}
        for s in [*draft_skills, *old_skills_list]:
            s_clean = str(s).strip()
            if s_clean and s_clean.lower() not in seen_sk and s_clean.lower() not in category_headings_lower:
                seen_sk.add(s_clean.lower())
                merged_skills.append(s_clean)

        if merged_skill_groups:
            old_skill_to_group: dict[str, str] = {}
            for gname, gitems in (old_profile.get("skill_groups") or {}).items():
                if isinstance(gitems, list):
                    for gs in gitems:
                        gs_low = str(gs).strip().lower()
                        if gs_low and gs_low not in old_skill_to_group:
                            old_skill_to_group[gs_low] = str(gname).strip()
            grouped_lower = {
                s.lower()
                for vals in merged_skill_groups.values()
                for s in vals
                if s
            }
            for s_clean in merged_skills:
                s_low = s_clean.lower()
                if s_low in grouped_lower:
                    continue
                target_group = old_skill_to_group.get(s_low, "")
                if target_group not in merged_skill_groups:
                    target_group = "ML & AI" if "ML & AI" in merged_skill_groups else "Additional Skills"
                merged_skill_groups.setdefault(target_group, []).append(s_clean)
                grouped_lower.add(s_low)

        old_skills = {s.lower() for s in old_profile.get("skills", [])}
        added_skills = [s for s in merged_skills if s.lower() not in old_skills]

        merged_experience = (
            parsed_cv.get("experience")
            or ([e.model_dump() for e in draft.experience] if draft else [])
            or old_profile.get("experience")
            or []
        )
        observed_urls: dict[str, str] = {}
        for raw_u in [
            *[_normalize_external_url(str(u)) for u in (attachment_bundle.get("links") or [])],
            *[_normalize_external_url(u) for u in _URL_RE.findall(resume_text or "")],
            *[u for repo in github_repos for u in (repo.get("links") or [])],
            *[_normalize_external_url(u) for u in _URL_RE.findall(portfolio_text or "")],
            *([msg_github] if msg_github else []),
            *([msg_portfolio] if msg_portfolio else []),
        ]:
            u = str(raw_u or "").strip()
            if u and _is_safe_https_url(u):
                observed_urls.setdefault(_norm_url_key(u), u)

        def _safe_links(raw_links: Any, allowed: Mapping[str, str] | None = None) -> list[str]:
            out: list[str] = []
            for raw_u in raw_links or []:
                u = str(raw_u or "").strip()
                if not u or not _is_safe_https_url(u):
                    continue
                if allowed is not None:
                    key = _norm_url_key(u)
                    if key not in allowed:
                        continue
                    u = allowed[key]
                if u not in out:
                    out.append(u)
            return out

        def _proj_key(name: Any) -> str:
            return re.sub(r"[^a-z0-9]+", "", str(name or "").lower())

        def _find_project_match(
            projects_list: list[dict[str, Any]],
            cand_name: str,
            cand_links: list[str] | None = None,
        ) -> dict[str, Any] | None:
            ck = _proj_key(cand_name)
            cand_link_keys = {_norm_url_key(u) for u in (cand_links or []) if u}
            for ep in projects_list:
                ek = _proj_key(ep.get("name"))
                if ck and ek and (
                    ek == ck or (min(len(ek), len(ck)) >= 5 and (ek in ck or ck in ek))
                ):
                    return ep
                if cand_link_keys and any(_norm_url_key(u) in cand_link_keys for u in (ep.get("links") or [])):
                    return ep
            return None

        def _link_matches_project(url: str, project_name: str) -> bool:
            m = _GITHUB_REPO_URL_RE.match(url.strip())
            if not m:
                return True
            repo = re.sub(r"\.git$", "", m.group(1), flags=re.IGNORECASE)
            rk, pk = _proj_key(repo), _proj_key(project_name)
            if rk and pk and (rk == pk or (min(len(rk), len(pk)) >= 5 and (rk in pk or pk in rk))):
                return True
            r_toks = _project_slug_tokens(repo)
            p_toks = _project_slug_tokens(project_name)
            return bool(r_toks and p_toks and _tokens_overlap(r_toks, p_toks, prefix_len=5))

        merged_projects: list[dict[str, Any]] = []
        for cp in parsed_cv.get("projects") or []:
            entry = {**cp, "links": _safe_links(cp.get("links"), allowed=observed_urls)}
            merged_projects.append(entry)

        for dp_model in (draft.projects if draft else []):
            dp = dp_model.model_dump()
            dp_name = str(dp.get("name") or "").strip()
            dp_key = _proj_key(dp_name)
            if not dp_name or not dp_key:
                continue
            dp_links = [
                u
                for u in _safe_links(dp.get("links"), allowed=observed_urls)
                if _link_matches_project(u, dp_name)
            ]
            match = _find_project_match(merged_projects, dp_name, dp_links)
            if match is not None:
                match_name = str(match.get("name") or dp_name)
                match_links = list(match.get("links") or [])
                for u in dp_links:
                    if u not in match_links and _link_matches_project(u, match_name):
                        match_links.append(u)
                match["links"] = match_links
                if not str(match.get("stack") or "").strip() and str(dp.get("stack") or "").strip():
                    match["stack"] = str(dp["stack"]).strip()
            else:
                dp_summary = str(dp.get("summary") or "").strip()
                if _LOW_SIGNAL_REPO_RE.search(dp_name) or _LOW_SIGNAL_REPO_RE.search(dp_summary):
                    continue
                dp["links"] = dp_links
                merged_projects.append(dp)

        for repo in github_repos:
            r_name = str(repo.get("name") or "").strip()
            r_owner = str(repo.get("owner") or "").strip()
            r_desc = str(repo.get("description") or "").strip()
            r_topics = list(repo.get("topics") or [])
            if not r_name or (r_owner and r_name.lower() == r_owner.lower()):
                continue
            if not r_desc and not r_topics:
                continue
            r_links = _safe_links(repo.get("links"), allowed=observed_urls)
            r_stack = ", ".join(dict.fromkeys(p for p in [repo.get("language") or "", *r_topics] if p))
            match = _find_project_match(merged_projects, r_name, r_links)
            if match is not None:
                match_links = list(match.get("links") or [])
                for u in r_links:
                    if u not in match_links:
                        match_links.append(u)
                match["links"] = match_links
                if not str(match.get("stack") or "").strip() and r_stack:
                    match["stack"] = r_stack
            elif r_desc and not _LOW_SIGNAL_REPO_RE.search(r_name) and not _LOW_SIGNAL_REPO_RE.search(r_desc):
                merged_projects.append(
                    {
                        "name": r_name,
                        "summary": r_desc,
                        "stack": r_stack,
                        "highlights": [r_desc],
                        "links": r_links,
                    }
                )

        for op in old_profile.get("projects") or []:
            if not isinstance(op, dict):
                continue
            op_name = str(op.get("name") or "").strip()
            op_sum = str(op.get("summary") or "").strip()
            if "private" not in op_name.lower() and "private" not in op_sum.lower():
                continue
            if _find_project_match(merged_projects, op_name) is not None:
                continue
            merged_projects.append(
                {
                    **op,
                    "links": _safe_links(op.get("links"), allowed=observed_urls),
                }
            )

        if not merged_projects:
            merged_projects = old_profile.get("projects") or []

        merged_leadership = (
            parsed_cv.get("leadership")
            or ([l.model_dump() for l in draft.leadership] if draft else [])
            or old_profile.get("leadership")
            or []
        )
        merged_education = (
            parsed_cv.get("education")
            or ([ed.model_dump() for ed in draft.education] if draft else [])
            or old_profile.get("education")
            or []
        )
        merged_certifications = (
            parsed_cv.get("certifications")
            or (list(draft.certifications) if draft else [])
            or old_profile.get("certifications")
            or []
        )
        draft_claims = [c.model_dump() for c in draft.claims] if draft else []
        merged_claims = _merge_claims_with_parsed_cv(
            draft_claims,
            {**parsed_cv, "projects": merged_projects, "education": merged_education},
        )
        if not merged_claims:
            merged_claims = draft_claims or list(old_profile.get("claims") or [])

        merged_links = {
            k: v
            for k, v in {
                **existing_links,
                **cv_links,
                **({"github": github_url} if github_url else {}),
                **({"portfolio": portfolio_url} if portfolio_url else {}),
            }.items()
            if v
        }

        new_profile.update(
            {
                "candidate_summary": clean_summary,
                "skills": merged_skills,
                "skill_groups": merged_skill_groups,
                "experience": merged_experience,
                "projects": merged_projects,
                "leadership": merged_leadership,
                "education": merged_education,
                "certifications": merged_certifications,
                "claims": merged_claims,
                "links": merged_links,
                "last_synced_discord_msg_id": msg_id,
            }
        )
        if parsed_cv.get("section_order"):
            new_profile["cv_section_order"] = parsed_cv["section_order"]
        if draft and draft.suggested_tiers:
            new_profile["positioning_tiers"] = [t.model_dump() for t in draft.suggested_tiers]

        new_ver = save_versioned_profile(p_path, old_profile, new_profile)
        if on_saved is not None:
            res = on_saved()
            if inspect.isawaitable(res):
                await res

        suggested_roles = [
            role
            for tier in new_profile.get("positioning_tiers", [])[:2]
            for role in tier.get("target_roles", [])[:2]
        ]
        summary_lines = [
            f"[job-radar] profile updated: v{old_ver} -> v{new_ver} ({new_profile.get('name') or 'Candidate'})",
            f"Skills: {len(merged_skills)} total (+{len(added_skills)} new: {', '.join(added_skills[:8]) or 'none'})",
            (
                f"Claims: {len(merged_claims)} | Experience: {len(merged_experience)} | "
                f"Projects: {len(merged_projects)} | Leadership: {len(merged_leadership)} | "
                f"Certifications: {len(merged_certifications)}"
            ),
            f"Top suggested roles: {', '.join(suggested_roles) or 'unchanged'}",
        ]
        diff_notes = (
            list(draft.diff_notes)
            if (draft and draft.diff_notes)
            else ([] if draft else ["Synced deterministically from CV & GitHub (LLM output truncated/unavailable)."])
        )
        if diff_notes:
            summary_lines.append("Changes: " + "; ".join(diff_notes[:4]))

        summary_text = "\n".join(summary_lines)
        if post_summary and target_channel:
            await send_discord_text(
                bot_token=bot_token,
                channel_id=target_channel,
                content=summary_text,
                client=http,
            )

        return {
            "updated": True,
            "old_version": old_ver,
            "profile_version": new_ver,
            "added_skills": added_skills,
            "claims_count": len(merged_claims),
            "msg_id": msg_id,
            "summary_text": summary_text,
        }
    finally:
        if owns_http:
            await http.aclose()
