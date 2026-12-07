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
from pypdf import PdfReader

from services.job_agent.discord_bot.digest import send_discord_text
from services.job_agent.schemas import ProfileUpdateDraft
from services.private_llm.client import PrivateLLMClient

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct-AWQ"
DISCORD_API_BASE = "https://discord.com/api/v10"
DISCORD_ATTACHMENT_HOSTS = {"cdn.discordapp.com", "media.discordapp.net"}
MAX_ATTACHMENT_BYTES = 5 * 1024 * 1024

_URL_RE = re.compile(r"https://[^\s<>()]+", re.IGNORECASE)
_GITHUB_USER_RE = re.compile(r"^https://(?:www\.)?github\.com/([A-Za-z0-9-]+)(?:[/?#].*)?$", re.IGNORECASE)
_STRIP_SCRIPT_STYLE_RE = re.compile(r"<(?:script|style)[^>]*>.*?</(?:script|style)>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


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


def extract_pdf_text(data: bytes, max_chars: int = 12000) -> str:
    """Extract text from PDF bytes using pypdf."""
    reader = PdfReader(io.BytesIO(data))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return "\n".join(p for p in pages if p)[:max_chars]


def parse_profile_urls(content: str) -> tuple[str | None, str | None]:
    """Extract GitHub URL and first non-GitHub safe HTTPS portfolio URL from a message."""
    github_url: str | None = None
    portfolio_url: str | None = None
    for raw in _URL_RE.findall(content or ""):
        url = raw.rstrip(".,;:!?")
        if not _is_safe_https_url(url):
            continue
        if _GITHUB_USER_RE.match(url):
            if github_url is None:
                github_url = url
        elif portfolio_url is None:
            portfolio_url = url
    return github_url, portfolio_url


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


async def _fetch_attachment_text(msg: dict[str, Any], client: httpx.AsyncClient) -> str:
    for att in msg.get("attachments") or []:
        filename = str(att.get("filename") or "").lower()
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
            return extract_pdf_text(resp.content)
        return resp.content.decode("utf-8", errors="replace")[:12000]
    return ""


async def fetch_github_summary(github_url: str, client: httpx.AsyncClient) -> str:
    """Fetch public GitHub repository metadata for a user URL."""
    m = _GITHUB_USER_RE.match(github_url.strip())
    if not m or not _is_safe_https_url(github_url):
        return ""
    username = m.group(1)
    api_url = f"https://api.github.com/users/{username}/repos?sort=updated&per_page=15"
    resp = await client.get(
        api_url,
        headers={"Accept": "application/vnd.github+json", "User-Agent": "job-radar/1.0"},
        timeout=15.0,
    )
    resp.raise_for_status()
    lines: list[str] = []
    for repo in resp.json():
        if repo.get("fork"):
            continue
        name = repo.get("name") or ""
        desc = (repo.get("description") or "").strip()
        lang = repo.get("language") or ""
        topics = ", ".join(repo.get("topics") or [])
        stars = int(repo.get("stargazers_count") or 0)
        lines.append(
            f"- {name} ({lang}, stars={stars}): {desc}" + (f" [topics: {topics}]" if topics else "")
        )
    return "\n".join(lines)[:6000]


async def fetch_portfolio_text(portfolio_url: str, client: httpx.AsyncClient) -> str:
    """Fetch and strip HTML from an HTTPS portfolio website."""
    if not _is_safe_https_url(portfolio_url):
        return ""
    resp = await client.get(portfolio_url, follow_redirects=True, timeout=15.0)
    resp.raise_for_status()
    if not _is_safe_https_url(str(resp.url)):
        return ""
    cleaned = _STRIP_SCRIPT_STYLE_RE.sub(" ", resp.text)
    cleaned = _HTML_TAG_RE.sub(" ", cleaned)
    return " ".join(html.unescape(cleaned).split())[:6000]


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
) -> list[dict[str, str]]:
    system = (
        "Compare the candidate's existing profile.json against their resume, GitHub repos, and portfolio site. "
        "Return strict JSON matching ProfileUpdateDraft.\n"
        "- Extract name, email, phone, and location if explicitly shown in the resume or existing profile (else empty string).\n"
        "- Preserve existing verified details if still accurate, and add real skills, experience, projects, education, "
        "and suggested positioning tiers found in the new materials.\n"
        "- Zero-fabrication rule: ONLY create claims with exact metrics/numbers that appear verbatim in the resume, "
        "GitHub summary, portfolio text, or existing profile. Never invent percentages, years, or counts.\n"
        "- Keep claim IDs concise and snake_case (e.g. work_telemetry_01, proj_iot_01).\n"
        "- In diff_notes, list short plain-English bullets summarizing what changed vs the existing profile."
    )
    user = (
        f"Existing profile.json:\n{json.dumps(old_profile, ensure_ascii=False)[:4000]}\n\n"
        f"Resume text:\n{resume_text or '(none provided)'}\n\n"
        f"GitHub repositories:\n{github_summary or '(none provided)'}\n\n"
        f"Portfolio website text:\n{portfolio_text or '(none provided)'}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


async def sync_profile_from_discord(
    *,
    profile_path: str = "./config/profile.json",
    model_id: str | None = None,
    force: bool = False,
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
    resolved_model = (
        model_id or src_env.get("PRIVATE_LLM_MODEL") or src_env.get("OPENAI_MODEL") or DEFAULT_MODEL_ID
    ).strip()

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
        github_url = msg_github or existing_links.get("github")
        portfolio_url = msg_portfolio or existing_links.get("portfolio")

        resume_text = await _fetch_attachment_text(msg, http)
        github_summary = ""
        if github_url:
            try:
                github_summary = await fetch_github_summary(github_url, http)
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

        extra_body = (
            {"chat_template_kwargs": {"enable_thinking": False}}
            if "qwen3" in resolved_model.lower()
            else None
        )
        owns_llm = llm_client is None
        llm = llm_client or PrivateLLMClient(
            base_url=src_env.get("PRIVATE_LLM_URL") or src_env.get("OPENAI_BASE_URL"),
            api_key=src_env.get("PRIVATE_LLM_API_KEY") or src_env.get("OPENAI_API_KEY"),
        )
        try:
            raw = await llm.complete_json(
                model=resolved_model,
                messages=_build_profile_messages(old_profile, resume_text, github_summary, portfolio_text),
                schema=ProfileUpdateDraft,
                temperature=0.0,
                max_tokens=3072,
                extra_body=extra_body,
            )
            draft = ProfileUpdateDraft.model_validate_json(raw)
        finally:
            if owns_llm:
                await llm.aclose()

        old_skills = {s.lower() for s in old_profile.get("skills", [])}
        added_skills = [s for s in draft.skills if s.lower() not in old_skills]

        new_profile = dict(old_profile)
        for contact_key in ("name", "email", "phone", "location"):
            val = str(getattr(draft, contact_key, "") or "").strip()
            if val:
                new_profile[contact_key] = val
        new_profile.update(
            {
                "candidate_summary": draft.candidate_summary.strip(),
                "skills": draft.skills,
                "experience": [e.model_dump() for e in draft.experience],
                "projects": [p.model_dump() for p in draft.projects],
                "education": [ed.model_dump() for ed in draft.education],
                "claims": [c.model_dump() for c in draft.claims],
                "links": {
                    k: v
                    for k, v in {
                        "github": github_url,
                        "portfolio": portfolio_url,
                        "linkedin": existing_links.get("linkedin"),
                    }.items()
                    if v
                },
                "last_synced_discord_msg_id": msg_id,
            }
        )
        if draft.suggested_tiers:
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
            f"[job-radar] profile updated: v{old_ver} -> v{new_ver}",
            f"Skills: {len(draft.skills)} total (+{len(added_skills)} new: {', '.join(added_skills[:8]) or 'none'})",
            f"Claims: {len(draft.claims)} | Projects: {len(draft.projects)} | Experience: {len(draft.experience)}",
            f"Top suggested roles: {', '.join(suggested_roles) or 'unchanged'}",
        ]
        if draft.diff_notes:
            summary_lines.append("Changes: " + "; ".join(draft.diff_notes[:4]))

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
            "claims_count": len(draft.claims),
            "msg_id": msg_id,
            "summary_text": summary_text,
        }
    finally:
        if owns_http:
            await http.aclose()
