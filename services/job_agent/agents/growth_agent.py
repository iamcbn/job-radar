from __future__ import annotations

import json
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

import httpx

from services.job_agent.agents.comp_router import (
    ROUTE_PATH_A,
    ROUTE_PATH_B,
    ROUTE_PATH_C,
    ROUTE_STRETCH,
    ROUTE_UNDISCLOSED,
)
from services.job_agent.db import _load_json_list, _parse_iso_utc, connect, init_db
from services.job_agent.discord_bot.digest import (
    COLOR_UNDISCLOSED,
    MAX_EMBED_CHARS,
    MAX_FIELD_CHARS,
    _embed_char_count,
    _truncate,
    send_discord_embeds,
)
from services.job_agent.schemas import WeeklyGrowthSprint
from services.private_llm.client import PrivateLLMClient

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct-AWQ"
_SKILL_ROUTES = (ROUTE_STRETCH, ROUTE_PATH_A, ROUTE_UNDISCLOSED, ROUTE_PATH_B, ROUTE_PATH_C)


def _in_window(ts: str | None, cutoff: datetime) -> bool:
    dt = _parse_iso_utc(ts)
    return dt is not None and dt >= cutoff


def collect_growth_metrics(
    db_path: str,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Aggregate 14-day missing skills and 7-day application funnel stats from SQLite."""
    ref_now = now or datetime.now(timezone.utc)
    cutoff_14d = ref_now - timedelta(days=14)
    cutoff_7d = ref_now - timedelta(days=7)

    conn = connect(db_path)
    try:
        eval_rows = conn.execute(
            """
            SELECT e.route, e.missing_skills, e.evaluated_at, e.human_flag, a.updated_at AS app_updated_at
            FROM evaluations e
            LEFT JOIN applications a ON e.job_id = a.job_id
            """
        ).fetchall()
        job_rows = conn.execute(
            "SELECT created_at, shortlisted, processed_at FROM jobs"
        ).fetchall()
        app_rows = conn.execute(
            "SELECT status, updated_at FROM applications"
        ).fetchall()
        outreach_rows = conn.execute(
            "SELECT status, sent_at, updated_at FROM outreach_contacts"
        ).fetchall()
    finally:
        conn.close()

    skill_counts: Counter[str] = Counter()
    display_labels: dict[str, Counter[str]] = {}
    for row in eval_rows:
        if row["route"] not in _SKILL_ROUTES or not _in_window(row["evaluated_at"], cutoff_14d):
            continue
        for raw_skill in _load_json_list(row["missing_skills"]):
            label = str(raw_skill).strip()
            if not label:
                continue
            key = label.lower()
            skill_counts[key] += 1
            display_labels.setdefault(key, Counter())[label] += 1

    top_missing_skills = [
        {"skill": display_labels[key].most_common(1)[0][0], "count": count}
        for key, count in skill_counts.most_common(10)
    ]

    funnel = {
        "fetched": sum(1 for r in job_rows if _in_window(r["created_at"], cutoff_7d)),
        "shortlisted": sum(
            1
            for r in job_rows
            if r["shortlisted"] and _in_window(r["processed_at"] or r["created_at"], cutoff_7d)
        ),
        "approved": sum(
            1 for r in app_rows if r["status"] == "approved" and _in_window(r["updated_at"], cutoff_7d)
        ),
        "outreach_sent": sum(1 for r in outreach_rows if _in_window(r["sent_at"], cutoff_7d)),
        "replies": sum(
            1
            for r in outreach_rows
            if r["status"] == "replied" and _in_window(r["updated_at"], cutoff_7d)
        ),
        "flagged_fake": sum(
            1
            for r in eval_rows
            if r["human_flag"] == "fake"
            and _in_window(r["app_updated_at"] or r["evaluated_at"], cutoff_7d)
        ),
    }
    return {"top_missing_skills": top_missing_skills, "funnel": funnel}


def _load_static_gaps(skills_assessment_path: str | Path | None = None) -> str:
    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        Path(skills_assessment_path) if skills_assessment_path else None,
        Path("/data/skills_assessment.md"),
        repo_root / "skills_assessment.md",
    ]
    for path in candidates:
        if path is not None and path.is_file():
            return path.read_text(encoding="utf-8")[:3000].strip()
    return ""


def build_growth_messages(
    metrics: dict[str, Any],
    static_gaps: str,
    profile_skills: list[str],
) -> list[dict[str, str]]:
    """Build single-call prompt for private-llm to plan next week's focused learning sprint."""
    system = (
        "You are a concise technical career coach. Return JSON matching WeeklyGrowthSprint.\n"
        "Pick 1-2 highest-leverage skills from the 14-day missing skills and static gap baseline, "
        "design 1 concrete micro-project/exercise, and estimate realistic weekly hours (1-20)."
    )
    user_payload = {
        "top_missing_skills_14d": metrics["top_missing_skills"],
        "weekly_funnel_7d": metrics["funnel"],
        "current_profile_skills": profile_skills[:40],
        "static_skills_assessment": static_gaps or "Not yet provided.",
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
    ]


def build_growth_embed(metrics: dict[str, Any], sprint: WeeklyGrowthSprint) -> dict[str, Any]:
    """Build Discord embed for #growth summarizing weekly funnel, top gaps, and sprint plan."""
    f = metrics["funnel"]
    funnel_val = (
        f"Fetched `{f['fetched']}` | Shortlisted `{f['shortlisted']}` | "
        f"Approved `{f['approved']}`\n"
        f"Outreach Sent `{f['outreach_sent']}` | Replies `{f['replies']}` | "
        f"Flagged Fake `{f['flagged_fake']}`"
    )
    gaps = metrics["top_missing_skills"]
    gaps_val = (
        "\n".join(f"• {g['skill']} (`{g['count']}x`)" for g in gaps[:8])
        if gaps
        else "No recurring missing skills logged in the last 14 days."
    )
    steps_val = "\n".join(f"{i}. {s}" for i, s in enumerate(sprint.micro_project_steps, 1))
    sprint_val = (
        f"**Focus:** {', '.join(sprint.focus_skills)} (~{sprint.estimated_hours} hrs)\n"
        f"**Micro-project:** {sprint.micro_project_title}\n"
        f"{steps_val}\n\n"
        f"**Why:** {sprint.rationale}"
    )
    embed: dict[str, Any] = {
        "title": "📈 Weekly Growth Review & Next-Week Sprint",
        "color": COLOR_UNDISCLOSED,
        "fields": [
            {"name": "7-Day Funnel", "value": _truncate(funnel_val, MAX_FIELD_CHARS), "inline": False},
            {"name": "Top Missing Skills (14d)", "value": _truncate(gaps_val, MAX_FIELD_CHARS), "inline": False},
            {"name": "Next-Week Learning Sprint", "value": _truncate(sprint_val, MAX_FIELD_CHARS), "inline": False},
        ],
        "footer": {"text": "Sunday Growth Agent | job-radar"},
    }
    while _embed_char_count(embed) > MAX_EMBED_CHARS and embed["fields"]:
        embed["fields"].pop()
    return embed


async def run_weekly_growth_review(
    *,
    db_path: str = "./data/job_agent.db",
    profile_path: str = "./config/profile.json",
    skills_assessment_path: str | Path | None = None,
    model_id: str | None = None,
    llm_client: PrivateLLMClient | None = None,
    discord_client: httpx.AsyncClient | None = None,
    env: Mapping[str, str] | None = None,
    now: datetime | None = None,
    post_to_discord: bool = True,
) -> dict[str, Any]:
    """Run Sunday Growth & Gap review: aggregate SQLite metrics, call LLM once, optionally post #growth."""
    init_db(db_path)
    src_env = env if env is not None else os.environ
    resolved_model = (
        model_id or src_env.get("PRIVATE_LLM_MODEL") or src_env.get("OPENAI_MODEL") or DEFAULT_MODEL_ID
    ).strip()

    metrics = collect_growth_metrics(db_path, now=now)
    profile_skills: list[str] = []
    prof_file = Path(profile_path)
    if prof_file.is_file():
        profile_data = json.loads(prof_file.read_text(encoding="utf-8"))
        profile_skills = [str(s) for s in (profile_data.get("skills") or [])]

    static_gaps = _load_static_gaps(skills_assessment_path)
    messages = build_growth_messages(metrics, static_gaps, profile_skills)

    owns_llm = llm_client is None
    client = llm_client or PrivateLLMClient(
        base_url=src_env.get("PRIVATE_LLM_URL") or src_env.get("OPENAI_BASE_URL"),
        api_key=src_env.get("PRIVATE_LLM_API_KEY") or src_env.get("OPENAI_API_KEY"),
        max_concurrency=2,
    )
    try:
        extra = (
            {"chat_template_kwargs": {"enable_thinking": False}}
            if "qwen3" in resolved_model.lower()
            else None
        )
        raw = await client.complete_json(
            model=resolved_model,
            messages=messages,
            schema=WeeklyGrowthSprint,
            temperature=0.2,
            max_tokens=700,
            extra_body=extra,
        )
        sprint = WeeklyGrowthSprint.model_validate_json(raw)
    finally:
        if owns_llm:
            await client.aclose()

    if post_to_discord:
        await send_discord_embeds(
            bot_token=src_env["DISCORD_BOT_TOKEN"],
            channel_id=src_env["DISCORD_GROWTH_CHANNEL_ID"],
            embeds=[build_growth_embed(metrics, sprint)],
            delay_seconds=0.0,
            client=discord_client,
        )

    return {"metrics": metrics, "sprint": sprint.model_dump()}
