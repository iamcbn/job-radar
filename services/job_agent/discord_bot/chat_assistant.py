from __future__ import annotations

import json
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping
from urllib.parse import urlparse

import httpx

from services.job_agent.agents.comp_router import ROUTE_PATH_C
from services.job_agent.agents.tailor_agent import (
    _candidate_language,
    fallback_grounded_bullets,
    generate_cover_letter_with_grounding,
    generate_tailored_summary_with_grounding,
    validate_cached_summary,
)
from services.job_agent.cv_docx import (
    DOCX_MIME_TYPE,
    build_converted_docx_filename,
    build_cover_letter_docx_filename,
    build_tailored_cv_docx_filename,
    convert_pdf_bytes_to_docx,
    generate_cover_letter_docx,
    generate_tailored_cv_docx,
    render_text_to_docx,
)
from services.job_agent.cv_pdf import (
    build_cover_letter_filename,
    build_tailored_cv_filename,
    format_first_and_surname,
    generate_cover_letter_pdf,
    generate_jobs_list_pdf,
    generate_tailored_cv_pdf,
)
from services.job_agent.db import (
    append_chat_turn,
    get_db_overview_stats,
    get_job_full,
    get_recent_chat_turns,
    init_db,
    query_jobs_for_chat,
    save_tailored_summary,
)
from services.job_agent.discord_bot.digest import (
    COLOR_PATH_A,
    COLOR_UNDISCLOSED,
    MAX_EMBED_CHARS,
    MAX_FIELD_CHARS,
    _embed_char_count,
    _post_discord_with_retry,
    _truncate,
)
from services.job_agent.profile_sync import (
    DISCORD_ATTACHMENT_HOSTS,
    MAX_ATTACHMENT_BYTES,
    _is_safe_https_url,
    extract_pdf_bundle,
    sync_profile_from_discord,
)
from services.private_llm.client import PrivateLLMClient, extra_body_for

DEFAULT_MODEL_ID = "Qwen/Qwen3-14B-AWQ"
DISCORD_API_BASE = "https://discord.com/api/v10"

_JOB_ID_REF_RE = re.compile(r"(?:#|\bjob\s*#?|\bid\s*#?)(\d{1,7})\b", re.IGNORECASE)
_RECENCY_RE = re.compile(
    r"\b(?:today|yesterday|recent|recently|latest|newest|new|this\s+week|last\s+24\s*h(?:ours?)?)\b",
    re.IGNORECASE,
)
_APPLIED_RE = re.compile(r"\b(?:applied|applications?|approved|outreach\s+sent)\b", re.IGNORECASE)
_UNAPPLIED_RE = re.compile(
    r"\b(?:unapplied|not\s+(?:yet\s+)?applied|haven'?t\s+applied|have\s+not\s+applied|"
    r"didn'?t\s+apply|did\s+not\s+apply|yet\s+to\s+apply|remaining\s+jobs?)\b",
    re.IGNORECASE,
)
_ELIGIBLE_RE = re.compile(r"\b(?:eligible|qualify|can\s+i\s+apply|to\s+apply(?:\s+to)?)\b", re.IGNORECASE)
_PATH_C_RE = re.compile(r"\b(?:path\s*c|fellowships?|residenc(?:y|ies))\b", re.IGNORECASE)
_PDF_LIST_RE = re.compile(r"\b(?:pdf|export|download|file|document)\b", re.IGNORECASE)
_WANTS_DOCX_RE = re.compile(r"\b(?:docx|word\s*(?:doc|document|file)?)\b|\.docx\b", re.IGNORECASE)
_WANTS_PDF_RE = re.compile(r"\bpdf\b", re.IGNORECASE)
_PURE_CONVERT_RE = re.compile(
    r"^\s*(?:please\s+)?(?:convert|turn|change|export|save)"
    r"(?:\s+(?:this|the)(?:\s+pdf|\s+file|\s+document)?)?"
    r"\s+(?:to|into)\s+(?:a\s+)?(?:\.?docx|word(?:\s+(?:doc|document|file))?)\s*[.!?]?\s*$",
    re.IGNORECASE,
)
_TERM_ALIASES = {
    "african": "africa",
    "british": "uk",
    "american": "usa",
    "german": "germany",
    "canadian": "canada",
    "european": "europe",
}
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "what", "which", "about", "from",
        "are", "have", "can", "you", "your", "show", "tell", "give", "jobs", "job",
        "roles", "role", "any", "how", "more", "compare", "should", "there", "were",
        "many", "new", "found", "today", "yesterday", "recent", "recently", "latest",
        "newest", "week", "much", "count", "total", "list",
        "applied", "apply", "application", "applications", "approved", "eligible",
        "pdf", "share", "shared", "send", "please", "export", "file", "document",
        "haven", "haven't", "havent", "didn", "didn't", "didnt", "not", "unapplied",
        "capable", "doing", "based", "country", "countries", "location", "locations",
        "remaining", "yet", "been", "has", "had", "was", "does",
        "path", "fellowship", "fellowships", "residency", "residencies",
    }
)

SLASH_COMMANDS: list[dict[str, Any]] = [
    {
        "name": "ask",
        "description": "Chat with Job Radar using live SQLite DB & profile",
        "options": [
            {
                "name": "question",
                "description": "Ask about jobs, Job #IDs, missing skills, or interview prep",
                "type": 3,
                "required": True,
            },
            {
                "name": "job_id",
                "description": "Optional Job ID (e.g. 6180) to inspect",
                "type": 4,
                "required": False,
            },
            {
                "name": "attach_cv",
                "description": "Attach tailored CV PDF for the referenced Job ID",
                "type": 5,
                "required": False,
            },
            {
                "name": "attach_cover_letter",
                "description": "Attach tailored Cover Letter for the referenced Job ID",
                "type": 5,
                "required": False,
            },
            {
                "name": "file",
                "description": "Optional PDF file to inspect, edit, or convert to .docx",
                "type": 11,
                "required": False,
            },
        ],
    },
    {
        "name": "jobs",
        "description": "Search your job database instantly (no GPU wait)",
        "options": [
            {
                "name": "search",
                "description": "Keyword in title, company, location, or description",
                "type": 3,
                "required": False,
            },
            {
                "name": "route",
                "description": "Filter by route",
                "type": 3,
                "required": False,
                "choices": [
                    {"name": "Apply (Path A)", "value": "Apply (Path A)"},
                    {"name": "Comp Undisclosed", "value": "Apply (Comp Undisclosed — Check)"},
                    {"name": "Path B — Your Call", "value": "Path B — Your Call"},
                    {"name": "Path C — Research & Fellowships", "value": ROUTE_PATH_C},
                    {"name": "Stretch", "value": "Stretch"},
                    {"name": "Unscored Eligible", "value": "unscored"},
                    {"name": "Applied / Approved", "value": "applied"},
                    {"name": "Unapplied Eligible", "value": "unapplied"},
                    {"name": "Eligible to Apply", "value": "eligible"},
                ],
            },
            {
                "name": "as_pdf",
                "description": "Attach full matching list as a PDF file",
                "type": 5,
                "required": False,
            },
        ],
    },
    {
        "name": "stats",
        "description": "Show live database & application funnel counts (no GPU wait)",
    },
    {
        "name": "profile",
        "description": "Sync your CV/GitHub/portfolio immediately (attach CV or read latest !profile)",
        "options": [
            {
                "name": "cv",
                "description": "Optional PDF/TXT/MD CV attachment to sync right now",
                "type": 11,
                "required": False,
            },
            {
                "name": "github",
                "description": "Optional GitHub profile URL",
                "type": 3,
                "required": False,
            },
            {
                "name": "portfolio",
                "description": "Optional portfolio website URL",
                "type": 3,
                "required": False,
            },
            {
                "name": "force",
                "description": "Force re-sync of the latest !profile message",
                "type": 5,
                "required": False,
            },
        ],
    },
    {
        "name": "growth",
        "description": "Track mastery, verify GitHub code, defend solutions, and promote skills",
        "options": [
            {
                "name": "action",
                "description": "Growth workflow action (default: status)",
                "type": 3,
                "required": False,
                "choices": [
                    {"name": "status", "value": "status"},
                    {"name": "submit", "value": "submit"},
                    {"name": "defend", "value": "defend"},
                    {"name": "retain", "value": "retain"},
                    {"name": "promote", "value": "promote"},
                ],
            },
            {
                "name": "skill",
                "description": "Target skill name (e.g. PyTorch, SQL Window Functions)",
                "type": 3,
                "required": False,
            },
            {
                "name": "repo",
                "description": "Public GitHub repo, tree, or commit URL (for submit)",
                "type": 3,
                "required": False,
            },
            {
                "name": "path",
                "description": "Optional relative subdir or test file inside repo (for submit)",
                "type": 3,
                "required": False,
            },
            {
                "name": "answer",
                "description": "Your written explanation for Gate 2/3 code defense (for defend)",
                "type": 3,
                "required": False,
            },
        ],
    },
]


async def register_discord_commands(
    *,
    env: Mapping[str, str] | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Register /ask, /jobs, /stats, and /profile on the Discord guild (instant) or globally."""
    src_env = env if env is not None else os.environ
    app_id = (src_env.get("DISCORD_APPLICATION_ID") or src_env.get("DISCORD_APP_ID") or "").strip()
    bot_token = (src_env.get("DISCORD_BOT_TOKEN") or "").strip()
    if not app_id or not bot_token:
        raise ValueError("DISCORD_APPLICATION_ID and DISCORD_BOT_TOKEN are required.")

    headers = {"Authorization": f"Bot {bot_token}"}
    guild_id = (src_env.get("DISCORD_GUILD_ID") or "").strip()

    owns_client = client is None
    http = client or httpx.AsyncClient()
    try:
        if not guild_id:
            for ch_key in (
                "DISCORD_CHAT_CHANNEL_ID",
                "DISCORD_ALERTS_CHANNEL_ID",
                "DISCORD_DIGEST_CHANNEL_ID",
                "DISCORD_OUTREACH_CHANNEL_ID",
            ):
                ch_id = (src_env.get(ch_key) or "").strip()
                if not ch_id:
                    continue
                r = await http.get(
                    f"{DISCORD_API_BASE}/channels/{ch_id}", headers=headers, timeout=10.0
                )
                if r.status_code == 200:
                    gid = str((r.json() or {}).get("guild_id") or "").strip()
                    if gid:
                        guild_id = gid
                        break

        scope = "global"
        if guild_id:
            guild_url = f"{DISCORD_API_BASE}/applications/{app_id}/guilds/{guild_id}/commands"
            resp = await http.put(guild_url, headers=headers, json=SLASH_COMMANDS, timeout=15.0)
            if resp.status_code in (200, 201):
                scope = "guild"
                data = resp.json()
                return {
                    "scope": scope,
                    "guild_id": guild_id,
                    "registered": [c.get("name") for c in data],
                }

        global_url = f"{DISCORD_API_BASE}/applications/{app_id}/commands"
        resp = await http.put(global_url, headers=headers, json=SLASH_COMMANDS, timeout=15.0)
        resp.raise_for_status()
        data = resp.json()
        return {
            "scope": scope,
            "guild_id": guild_id or None,
            "registered": [c.get("name") for c in data],
        }
    finally:
        if owns_client:
            await http.aclose()


async def patch_interaction_reply(
    client: httpx.AsyncClient,
    app_id: str,
    interaction_token: str,
    *,
    content: str = "",
    embeds: list[dict[str, Any]] | None = None,
    components: list[dict[str, Any]] | None = None,
    attachment: tuple[str, bytes, str] | None = None,
    attachments: list[tuple[str, bytes, str]] | None = None,
) -> None:
    """Edit the deferred @original interaction response with text, embeds, buttons, and optional files."""
    if not app_id or not interaction_token:
        return
    url = f"{DISCORD_API_BASE}/webhooks/{app_id}/{interaction_token}/messages/@original"
    body: dict[str, Any] = {}
    if content:
        body["content"] = content[:2000]
    if embeds:
        body["embeds"] = embeds
    if components:
        body["components"] = components
    if not body:
        body["content"] = "Done."

    all_attachments: list[tuple[str, bytes, str]] = []
    if attachment is not None:
        all_attachments.append(attachment)
    if attachments:
        all_attachments.extend(attachments)

    if all_attachments:
        await _post_discord_with_retry(
            client,
            url,
            {},
            method="PATCH",
            data={"payload_json": json.dumps(body)},
            files={f"files[{i}]": att for i, att in enumerate(all_attachments)},
        )
    else:
        await _post_discord_with_retry(client, url, {}, body, method="PATCH")


def _build_stats_embed(stats: dict[str, Any]) -> dict[str, Any]:
    routes = stats.get("by_route") or {}
    route_lines = "\n".join(
        f"• **{name}**: `{cnt}`" for name, cnt in sorted(routes.items())
    ) or "No scored jobs yet."
    gaps = stats.get("top_missing_skills") or []
    gaps_text = ", ".join(f"{g['skill']} ({g['count']}x)" for g in gaps) or "None logged"
    funnel = (
        f"Approved `{stats['approved']}` | Skipped `{stats['skipped']}` | "
        f"Outreach Sent `{stats['outreach_sent']}` | Replies `{stats['replies']}` | "
        f"Flagged Fake `{stats['flagged_fake']}`"
    )
    embed: dict[str, Any] = {
        "title": "Job Radar Database Overview",
        "color": COLOR_PATH_A,
        "fields": [
            {
                "name": "Pipeline Counts",
                "value": (
                    f"Total `{stats['total_jobs']}` | Eligible `{stats['eligible_jobs']}` | "
                    f"Shortlisted `{stats['shortlisted_jobs']}` | Evaluated `{stats['evaluated_jobs']}`"
                    f" | New Today `{stats.get('new_jobs_today', 0)}` (24h: `{stats.get('new_jobs_24h', 0)}`)"
                ),
                "inline": False,
            },
            {"name": "By Route", "value": _truncate(route_lines, MAX_FIELD_CHARS), "inline": False},
            {"name": "Application Funnel", "value": _truncate(funnel, MAX_FIELD_CHARS), "inline": False},
            {"name": "Top Missing Skills", "value": _truncate(gaps_text, MAX_FIELD_CHARS), "inline": False},
        ],
    }
    while _embed_char_count(embed) > MAX_EMBED_CHARS and embed["fields"]:
        embed["fields"].pop()
    return embed


def _build_jobs_pdf_attachment(
    rows: list[dict[str, Any]],
    label: str,
    ref_now: datetime,
) -> tuple[str, bytes, str]:
    slug = re.sub(r"[^a-z0-9]+", "_", (label or "matching").lower()).strip("_") or "matching"
    title_label = (
        "Applied / Approved Jobs"
        if slug == "applied"
        else (
            "Unapplied Eligible Jobs"
            if slug == "unapplied"
            else (
                "Path C Research & Fellowships"
                if "path_c" in slug
                else ("Eligible Jobs to Apply" if slug == "eligible" else f"Jobs List ({label})")
            )
        )
    )
    pdf_bytes = generate_jobs_list_pdf(
        rows,
        title=f"Job Radar - {title_label}",
        subtitle=f"Generated {ref_now.strftime('%Y-%m-%d %H:%M UTC')} | {len(rows)} job(s)",
    )
    fname = f"jobs_{slug[:24]}_{ref_now.strftime('%Y%m%d')}.pdf"
    return (fname, pdf_bytes, "application/pdf")


def _build_jobs_embed(
    rows: list[dict[str, Any]],
    search: str,
    route: str,
    total_count: int | None = None,
) -> dict[str, Any]:
    lines: list[str] = []
    for r in rows[:10]:
        r_tag = r.get("route") or "Unscored"
        fit_str = f"fit `{r['fit_score']}/100`" if r.get("fit_score") is not None else "unscored"
        auth_str = r.get("auth_tag") or "n/a"
        app_str = f" | status `{r['app_status']}`" if r.get("app_status") else ""
        outreach_str = f" | outreach `{r['outreach_status']}`" if r.get("outreach_status") else ""
        url = r.get("url") or ""
        link = f"[Apply]({url})" if url else "no url"
        entry = (
            f"**#{r['job_id']}** — **{r['title']}** @ {r['company']}\n"
            f"`{r_tag}` | {fit_str} | `{auth_str}`{app_str}{outreach_str} | {link}"
        )
        if sum(len(x) + 1 for x in lines) + len(entry) > 3800:
            break
        lines.append(entry)

    filters = [p for p in (f"search=`{search}`" if search else "", f"route=`{route}`" if route else "") if p]
    title = "Matching Jobs" + (f" ({', '.join(filters)})" if filters else "")
    footer_text = (
        f"Showing {len(lines)} of {total_count} job(s) | Tip: /jobs route:{route or 'eligible'} as_pdf:True"
        if total_count is not None and total_count > len(lines)
        else f"Showing {len(lines)} job(s) | Tip: /ask job_id:<ID> question:..."
    )
    return {
        "title": _truncate(title, 256),
        "description": "\n\n".join(lines) or "No matching jobs found in SQLite.",
        "color": COLOR_UNDISCLOSED,
        "footer": {"text": footer_text},
    }


def _extract_query_terms(question: str) -> tuple[list[int], str]:
    ids: list[int] = []
    for m in _JOB_ID_REF_RE.findall(question or ""):
        jid = int(m)
        if jid not in ids:
            ids.append(jid)
    words: list[str] = []
    for raw_w in re.findall(r"[a-z0-9+#.-]+", (question or "").lower()):
        if len(raw_w) < 3 or raw_w in _STOPWORDS or raw_w.isdigit():
            continue
        norm = _TERM_ALIASES.get(raw_w, raw_w)
        if norm not in words:
            words.append(norm)
    return ids[:3], " ".join(words[:5])


def _compact_job_context(rec: dict[str, Any]) -> dict[str, Any]:
    return {
        "job_id": rec.get("job_id"),
        "company": rec.get("company"),
        "title": rec.get("title"),
        "location": rec.get("location"),
        "is_remote": rec.get("is_remote"),
        "url": rec.get("url"),
        "created_at": rec.get("created_at"),
        "published_at": rec.get("published_at"),
        "first_seen_at": rec.get("first_seen_at"),
        "evaluated_at": rec.get("evaluated_at"),
        "route": rec.get("route"),
        "fit_score": rec.get("fit_score"),
        "trust_score": rec.get("trust_score"),
        "auth_tag": rec.get("auth_tag"),
        "safe_comp_label": rec.get("safe_comp_label"),
        "missing_skills": rec.get("missing_skills") or [],
        "rationale": (rec.get("rationale") or "")[:400],
        "description_excerpt": (rec.get("description") or "")[:1200],
        "app_status": rec.get("app_status"),
    }


def _resolve_doc_format(question: str) -> str:
    has_docx = bool(_WANTS_DOCX_RE.search(question or ""))
    has_pdf = bool(_WANTS_PDF_RE.search(question or ""))
    if has_docx and has_pdf:
        return "both"
    return "docx" if has_docx else "pdf"


async def _download_discord_pdf(
    att: Mapping[str, Any],
    client: httpx.AsyncClient,
) -> tuple[str, bytes]:
    raw_filename = str(att.get("filename") or "document.pdf").strip() or "document.pdf"
    content_type = str(att.get("content_type") or "").lower()
    if not raw_filename.lower().endswith(".pdf") and not content_type.startswith("application/pdf"):
        raise ValueError(f"Unsupported file `{raw_filename}` — please attach a `.pdf` file.")
    url = str(att.get("url") or "").strip()
    parsed = urlparse(url)
    if not _is_safe_https_url(url) or (parsed.hostname or "").lower() not in DISCORD_ATTACHMENT_HOSTS:
        raise ValueError("Attachment URL must originate from a trusted Discord CDN host.")
    size = int(att.get("size") or 0)
    if size > MAX_ATTACHMENT_BYTES:
        raise ValueError(f"Attachment `{raw_filename}` exceeds the {MAX_ATTACHMENT_BYTES // (1024 * 1024)} MB limit.")
    resp = await client.get(url, timeout=20.0)
    resp.raise_for_status()
    if len(resp.content) > MAX_ATTACHMENT_BYTES:
        raise ValueError(f"Attachment `{raw_filename}` exceeds the {MAX_ATTACHMENT_BYTES // (1024 * 1024)} MB limit.")
    return raw_filename, resp.content


async def execute_slash_command(
    command_name: str,
    options: Mapping[str, Any],
    channel_id: str,
    interaction_token: str,
    *,
    db_path: str = "./data/job_agent.db",
    profile_path: str | Path = "./config/profile.json",
    model_id: str | None = None,
    llm_client: PrivateLLMClient | None = None,
    discord_client: httpx.AsyncClient | None = None,
    env: Mapping[str, str] | None = None,
    on_saved: Callable[[], Any] | None = None,
    sandbox_runner: Callable[[str, str], Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Execute /stats, /jobs, /profile, /growth, or /ask and PATCH the deferred Discord @original reply."""
    import inspect

    src_env = env if env is not None else os.environ
    app_id = (src_env.get("DISCORD_APPLICATION_ID") or src_env.get("DISCORD_APP_ID") or "").strip()
    cmd = (command_name or "").strip().lower()

    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)

    prof_file = Path(profile_path)
    profile: dict[str, Any] = (
        json.loads(prof_file.read_text(encoding="utf-8")) if prof_file.is_file() else {}
    )
    local_locations = [
        str(x) for x in ((profile.get("work_authorization") or {}).get("local_locations") or [])
    ]

    owns_dc = discord_client is None
    dc = discord_client or httpx.AsyncClient()
    try:
        try:
            init_db(db_path)

            if cmd == "stats":
                stats = get_db_overview_stats(db_path, now=ref_now, local_locations=local_locations)
                await patch_interaction_reply(
                    dc, app_id, interaction_token, embeds=[_build_stats_embed(stats)]
                )
                return {"ok": True, "command": "stats", "stats": stats}

            if cmd == "jobs":
                search = str(options.get("search") or "").strip()
                route = str(options.get("route") or "").strip()
                as_pdf = bool(options.get("as_pdf"))
                rows = query_jobs_for_chat(
                    db_path, search=search, route=route, limit=500 if as_pdf else 10
                )
                attachment = (
                    _build_jobs_pdf_attachment(rows, route or search or "matching", ref_now)
                    if as_pdf
                    else None
                )
                await patch_interaction_reply(
                    dc,
                    app_id,
                    interaction_token,
                    embeds=[_build_jobs_embed(rows, search, route, total_count=len(rows))],
                    attachment=attachment,
                )
                return {"ok": True, "command": "jobs", "count": len(rows), "attached_pdf": as_pdf}

            if cmd == "profile":
                cv_att = options.get("cv_attachment")
                github_opt = str(options.get("github") or "").strip()
                portfolio_opt = str(options.get("portfolio") or "").strip()
                direct_msg: dict[str, Any] | None = None
                if cv_att or github_opt or portfolio_opt:
                    direct_msg = {
                        "id": f"slash_{interaction_token[:16]}",
                        "content": " ".join(p for p in ("!profile", github_opt, portfolio_opt) if p),
                        "attachments": [cv_att] if isinstance(cv_att, dict) else [],
                    }
                res = await sync_profile_from_discord(
                    profile_path=str(profile_path),
                    model_id=model_id,
                    force=bool(options.get("force")) or direct_msg is not None,
                    prefer_batch=False,
                    llm_client=llm_client,
                    http_client=dc,
                    env=src_env,
                    on_saved=on_saved,
                    post_summary=False,
                    direct_message=direct_msg,
                    channel_id_override=channel_id,
                )
                if res.get("updated"):
                    ver = res.get("profile_version")
                    reply = f"✅ {res.get('summary_text') or f'Profile updated to v{ver}.'}"
                elif res.get("reason") == "message_content_intent_disabled":
                    reply = (
                        "⚠️ Discord returned empty message content/attachments for `!profile`. "
                        "Either attach your CV directly with `/profile cv:<file>` or enable **Message Content Intent** "
                        "in the Discord Developer Portal -> Bot."
                    )
                elif res.get("reason") == "already_synced":
                    reply = (
                        f"ℹ️ Already synced (`v{res.get('profile_version')}`). "
                        "Run `/profile force:True` or attach a new CV with `/profile cv:<file>`."
                    )
                else:
                    reply = (
                        f"ℹ️ Profile not updated (`{res.get('reason')}`, current `v{res.get('profile_version')}`). "
                        "Post `!profile` with your CV in `#chat` or pass `/profile cv:<file>`."
                    )
                await patch_interaction_reply(dc, app_id, interaction_token, content=reply)
                return {"ok": True, "command": "profile", **res}

            if cmd == "growth":
                from services.job_agent.agents.growth_agent import handle_growth_command

                res = await handle_growth_command(
                    options,
                    db_path=db_path,
                    profile_path=profile_path,
                    sandbox_runner=sandbox_runner,
                    model_id=model_id,
                    llm_client=llm_client,
                    env=src_env,
                    on_saved=on_saved,
                    now=ref_now,
                )
                await patch_interaction_reply(
                    dc,
                    app_id,
                    interaction_token,
                    content=str(res.get("content") or ""),
                    embeds=res.get("embeds"),
                    components=res.get("components"),
                )
                return {"command": "growth", **res}

            if cmd != "ask":
                await patch_interaction_reply(
                    dc, app_id, interaction_token, content=f"Unsupported command: `{cmd}`"
                )
                return {"ok": False, "command": cmd, "error": "unsupported_command"}

            question = str(options.get("question") or "").strip()
            explicit_jid = options.get("job_id")
            attach_cv = bool(options.get("attach_cv"))
            attach_cover_letter = bool(options.get("attach_cover_letter"))
            doc_format = _resolve_doc_format(question)
            ref_ids, search_terms = _extract_query_terms(question)
            wants_recent = bool(_RECENCY_RE.search(question))
            if explicit_jid is not None:
                jid_int = int(explicit_jid)
                if jid_int not in ref_ids:
                    ref_ids.insert(0, jid_int)

            uploaded_att = options.get("file_attachment")
            uploaded_name = ""
            uploaded_pdf_bytes: bytes | None = None
            uploaded_doc: dict[str, Any] | None = None
            if isinstance(uploaded_att, dict):
                uploaded_name, uploaded_pdf_bytes = await _download_discord_pdf(uploaded_att, dc)
                if (not question or _PURE_CONVERT_RE.match(question)) and not ref_ids:
                    docx_bytes, meta = convert_pdf_bytes_to_docx(uploaded_pdf_bytes)
                    out_fname = build_converted_docx_filename(uploaded_name)
                    answer = (
                        f"✅ Converted `{uploaded_name}` ({meta['page_count']} page(s), "
                        f"{meta['char_count']} chars) to `{out_fname}`."
                    )
                    append_chat_turn(db_path, channel_id or "default", "user", question or f"/ask convert {uploaded_name}")
                    append_chat_turn(db_path, channel_id or "default", "assistant", answer[:1900])
                    if on_saved is not None:
                        res = on_saved()
                        if inspect.isawaitable(res):
                            await res
                    reply_text = f"> **Q:** {_truncate(' '.join(question.split()), 220)}\n\n{answer}" if question else answer
                    await patch_interaction_reply(
                        dc,
                        app_id,
                        interaction_token,
                        content=reply_text[:1950],
                        attachment=(out_fname, docx_bytes, DOCX_MIME_TYPE),
                    )
                    return {
                        "ok": True,
                        "command": "ask",
                        "referenced_job_ids": [],
                        "attached_cv": False,
                        "attached_cover_letter": False,
                        "attached_pdf": False,
                        "attached_docx": True,
                    }
                bundle = extract_pdf_bundle(uploaded_pdf_bytes, max_chars=12000)
                uploaded_doc = {
                    "filename": uploaded_name,
                    "text": bundle["text"],
                    "links": bundle.get("links") or [],
                }

            referenced_jobs: list[dict[str, Any]] = []
            for jid in ref_ids[:3]:
                rec = get_job_full(db_path, jid)
                if rec is not None:
                    referenced_jobs.append(rec)

            intent_route = (
                "unapplied"
                if _UNAPPLIED_RE.search(question)
                else (
                    "applied"
                    if _APPLIED_RE.search(question)
                    else (
                        ROUTE_PATH_C
                        if _PATH_C_RE.search(question)
                        else ("eligible" if _ELIGIBLE_RE.search(question) else "")
                    )
                )
            )
            wants_list_pdf = bool(
                intent_route and not referenced_jobs and _PDF_LIST_RE.search(question)
            )
            list_rows: list[dict[str, Any]] = []
            search_match_count: int | None = None
            if intent_route:
                list_rows = query_jobs_for_chat(
                    db_path,
                    search=search_terms,
                    route=intent_route,
                    limit=500 if wants_list_pdf else 25,
                    match_any=True,
                    recent_first=wants_recent,
                )
                if not list_rows and search_terms:
                    list_rows = query_jobs_for_chat(
                        db_path,
                        route=intent_route,
                        limit=500 if wants_list_pdf else 25,
                        recent_first=wants_recent,
                    )
                matched_rows = list_rows[:15]
            elif search_terms:
                matched_rows = query_jobs_for_chat(
                    db_path,
                    search=search_terms,
                    limit=15,
                    match_any=True,
                    recent_first=wants_recent,
                )
                search_match_count = len(matched_rows)
            else:
                matched_rows = query_jobs_for_chat(
                    db_path,
                    limit=8 if wants_recent else 6,
                    recent_first=wants_recent,
                )

            stats = get_db_overview_stats(db_path, now=ref_now, local_locations=local_locations)
            compact_profile = {
                "candidate_summary": profile.get("candidate_summary", ""),
                "skills": profile.get("skills", []),
                "experience": profile.get("experience", []),
                "projects": profile.get("projects", []),
                "education": profile.get("education", []),
            }
            db_context: dict[str, Any] = {
                "db_stats": stats,
                "referenced_jobs": [_compact_job_context(r) for r in referenced_jobs],
                "matching_jobs": matched_rows,
                "candidate_profile": compact_profile,
            }
            if search_match_count is not None:
                db_context["search_query"] = search_terms
                db_context["search_match_count"] = search_match_count
            if intent_route:
                db_context["matched_list_filter"] = intent_route
                db_context["matched_list_total"] = len(list_rows)
                db_context["pdf_attached"] = wants_list_pdf
            if uploaded_doc is not None:
                db_context["uploaded_document"] = uploaded_doc

            history = get_recent_chat_turns(db_path, channel_id or "default", limit=6)
            try:
                tz_offset = float(src_env.get("DISPLAY_TIMEZONE_OFFSET_HOURS") or 0)
            except ValueError:
                tz_offset = 0.0
            tz_label = (src_env.get("DISPLAY_TIMEZONE_LABEL") or "UTC").strip() or "UTC"
            local_now = ref_now.astimezone(timezone(timedelta(hours=tz_offset)))
            time_note = (
                f"{ref_now.strftime('%Y-%m-%d %H:%M UTC')}"
                + (f" ({local_now.strftime('%Y-%m-%d %H:%M')} {tz_label})" if tz_offset else "")
            )
            docx_edit_note = (
                " When the user asks to edit, rewrite, or convert `uploaded_document` into a `.docx`, "
                "output ONLY the clean, complete revised document text using `#` headings and `-` bullet points "
                "so it can be rendered directly to `.docx`."
                if (uploaded_doc is not None and doc_format in ("docx", "both"))
                else ""
            )
            lang = _candidate_language(profile)
            system_msg = (
                "You are the candidate's Job Radar assistant inside Discord #chat. "
                f"Current time: {time_note}. "
                f"Write strictly in {lang} spelling and phrasing. "
                "Answer concisely (under 1800 chars) using ONLY the provided SQLite database records and candidate profile. "
                "For count, location, or recency questions, use db_stats fields "
                "(`new_jobs_today`, `new_jobs_24h`, `new_jobs_7d`, `evaluated_today`, `last_sourcing_at`, "
                "`local_jobs`, `local_eligible`, `unapplied_eligible`, `top_locations`) and job `created_at` timestamps. "
                "If `search_match_count` is 0, clearly state that 0 jobs matched `search_query` rather than guessing from chat history. "
                "When `matched_list_filter` is set, summarize the matching `unapplied`/`applied`/`eligible` roles with Job #<id> and links; "
                "if `pdf_attached` is true, mention that the full PDF is attached, and for large lists without a PDF mention `/jobs route:unapplied as_pdf:True` (or asking 'as a pdf'). "
                "Cite Job #<id> when discussing specific roles, never invent metrics or private compensation figures, "
                "and say clearly if a detail is not in the database."
                f"{docx_edit_note}"
            )
            context_limit = 16000 if uploaded_doc is not None else 12000
            user_msg = (
                f"Database & Profile Context (JSON):\n{json.dumps(db_context, ensure_ascii=False)[:context_limit]}\n\n"
                f"User Question:\n{question}"
            )
            messages = [{"role": "system", "content": system_msg}, *history, {"role": "user", "content": user_msg}]

            resolved_model = (
                model_id or src_env.get("PRIVATE_LLM_MODEL") or src_env.get("OPENAI_MODEL") or DEFAULT_MODEL_ID
            ).strip()
            extra_body = extra_body_for(resolved_model)

            attachments: list[tuple[str, bytes, str]] = []
            wants_cover_letter = attach_cover_letter or (
                len(referenced_jobs) == 1
                and bool(re.search(r"\b(?:cover\s+letter|application\s+letter|motivation\s+letter)\b", question, re.I))
            )
            wants_cv = attach_cv or (
                len(referenced_jobs) == 1
                and uploaded_doc is None
                and (
                    bool(re.search(r"\b(?:cv|resume)\b", question, re.I))
                    or ((bool(_WANTS_PDF_RE.search(question)) or bool(_WANTS_DOCX_RE.search(question))) and not wants_cover_letter)
                )
            )
            attached_cv = bool(wants_cv and referenced_jobs and profile)
            attached_cover_letter = bool(wants_cover_letter and referenced_jobs and profile)

            async def _build_tailored_cv_attachments(
                target_job: dict[str, Any],
                fmt: str,
            ) -> list[tuple[str, bytes, str]]:
                draft = dict(target_job.get("draft") or {})
                if not draft.get("bullets"):
                    draft["bullets"] = [
                        b.model_dump() for b in fallback_grounded_bullets(target_job, profile, limit=4)
                    ]
                cached_summary = str(draft.get("tailored_summary") or "").strip()
                wants_custom_focus = bool(
                    re.search(
                        r"\b(?:highlight|focus|emphasize|incorporate|values?|ideology|strongest)\b",
                        question,
                        re.IGNORECASE,
                    )
                )
                if not validate_cached_summary(cached_summary, target_job, profile) or wants_custom_focus:
                    summary = await generate_tailored_summary_with_grounding(
                        target_job,
                        profile,
                        llm_client=llm_client,
                        model=model_id,
                        env=src_env,
                        user_instructions=question,
                    )
                    draft["tailored_summary"] = summary
                    save_tailored_summary(db_path, int(target_job["job_id"]), summary, now=ref_now)
                target_job["draft"] = draft
                cand_name = str(profile.get("name") or src_env.get("CANDIDATE_NAME") or "")
                co = str(target_job.get("company") or "")
                ti = str(target_job.get("title") or "")
                jid = int(target_job["job_id"])
                built: list[tuple[str, bytes, str]] = []
                if fmt in ("pdf", "both"):
                    pdf_bytes = generate_tailored_cv_pdf(target_job, profile, env=src_env)
                    fname = build_tailored_cv_filename(co, ti, jid, candidate_name=cand_name)
                    built.append((fname, pdf_bytes, "application/pdf"))
                if fmt in ("docx", "both"):
                    docx_bytes = generate_tailored_cv_docx(target_job, profile, env=src_env)
                    d_fname = build_tailored_cv_docx_filename(co, ti, jid, candidate_name=cand_name)
                    built.append((d_fname, docx_bytes, DOCX_MIME_TYPE))
                return built

            answer = ""
            if attached_cover_letter:
                target = referenced_jobs[0]
                cand_name = str(profile.get("name") or src_env.get("CANDIDATE_NAME") or "")
                display_name = format_first_and_surname(cand_name) or cand_name.strip()
                cover_letter = await generate_cover_letter_with_grounding(
                    target,
                    profile,
                    llm_client=llm_client,
                    model=model_id,
                    env=src_env,
                    user_instructions=question,
                )
                co = str(target.get("company") or "")
                ti = str(target.get("title") or "")
                jid = int(target["job_id"])
                if doc_format in ("pdf", "both"):
                    cl_bytes = generate_cover_letter_pdf(
                        target,
                        profile,
                        cover_letter,
                        env=src_env,
                        now=ref_now,
                    )
                    cl_fname = build_cover_letter_filename(co, ti, jid, candidate_name=cand_name)
                    attachments.append((cl_fname, cl_bytes, "application/pdf"))
                if doc_format in ("docx", "both"):
                    cl_docx_bytes = generate_cover_letter_docx(
                        target,
                        profile,
                        cover_letter,
                        env=src_env,
                        now=ref_now,
                    )
                    cl_docx_fname = build_cover_letter_docx_filename(co, ti, jid, candidate_name=cand_name)
                    attachments.append((cl_docx_fname, cl_docx_bytes, DOCX_MIME_TYPE))
                if attached_cv:
                    attachments.extend(await _build_tailored_cv_attachments(target, doc_format))
                greeting = str(cover_letter.get("greeting") or "Dear Hiring Team,").strip()
                paragraphs = [str(p).strip() for p in (cover_letter.get("paragraphs") or []) if str(p).strip()]
                closing = str(cover_letter.get("closing") or "Sincerely,").strip()
                signoff = f"{closing}\n{display_name}" if display_name else closing
                answer = "\n\n".join([greeting, *paragraphs, signoff])
            else:
                owns_llm = llm_client is None
                llm_succeeded = False
                try:
                    llm = llm_client or PrivateLLMClient(
                        base_url=src_env.get("PRIVATE_LLM_URL") or src_env.get("OPENAI_BASE_URL"),
                        api_key=src_env.get("PRIVATE_LLM_API_KEY") or src_env.get("OPENAI_API_KEY"),
                    )
                    try:
                        answer = await llm.complete_text(
                            model=resolved_model,
                            messages=messages,
                            temperature=0.2,
                            max_tokens=1400 if (uploaded_doc is not None and doc_format in ("docx", "both")) else 900,
                            extra_body=extra_body,
                        )
                        llm_succeeded = True
                    finally:
                        if owns_llm:
                            await llm.aclose()
                except Exception:
                    lines = [
                        f"LLM endpoint unavailable right now; here is what SQLite has (`{stats['evaluated_jobs']}` evaluated / `{stats['total_jobs']}` total):"
                    ]
                    for r in (referenced_jobs or matched_rows)[:5]:
                        lines.append(
                            f"• **#{r['job_id']}** {r['title']} @ {r['company']} — `{r.get('route') or 'unscored'}` (fit `{r.get('fit_score')}`)"
                        )
                    answer = "\n".join(lines)

                if attached_cv:
                    attachments.extend(await _build_tailored_cv_attachments(referenced_jobs[0], doc_format))
                elif uploaded_doc is not None and doc_format in ("docx", "both") and uploaded_pdf_bytes is not None:
                    out_fname = build_converted_docx_filename(uploaded_name)
                    if llm_succeeded and answer.strip():
                        docx_bytes = render_text_to_docx(answer)
                    else:
                        docx_bytes, _ = convert_pdf_bytes_to_docx(uploaded_pdf_bytes)
                    attachments.append((out_fname, docx_bytes, DOCX_MIME_TYPE))
                elif wants_list_pdf:
                    attachments.append(_build_jobs_pdf_attachment(list_rows, intent_route, ref_now))

            append_chat_turn(db_path, channel_id or "default", "user", question)
            append_chat_turn(db_path, channel_id or "default", "assistant", answer[:1900])
            if on_saved is not None:
                res = on_saved()
                if inspect.isawaitable(res):
                    await res

            reply_text = f"> **Q:** {_truncate(' '.join(question.split()), 220)}\n\n{answer}" if question else answer
            await patch_interaction_reply(
                dc,
                app_id,
                interaction_token,
                content=reply_text[:1950],
                attachments=attachments or None,
            )
            has_pdf = any(mime == "application/pdf" for _, _, mime in attachments)
            has_docx = any(mime == DOCX_MIME_TYPE for _, _, mime in attachments)
            return {
                "ok": True,
                "command": "ask",
                "referenced_job_ids": [r.get("job_id") for r in referenced_jobs],
                "attached_cv": attached_cv,
                "attached_cover_letter": attached_cover_letter,
                "attached_pdf": has_pdf,
                "attached_docx": has_docx,
            }
        except Exception as exc:
            try:
                await patch_interaction_reply(
                    dc,
                    app_id,
                    interaction_token,
                    content=f"⚠️ Command `/{cmd}` failed: {type(exc).__name__}: {str(exc)[:300]}",
                )
            except Exception:
                pass
            return {"ok": False, "command": cmd, "error": str(exc)}
    finally:
        if owns_dc:
            await dc.aclose()
