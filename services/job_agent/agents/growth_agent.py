from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping

import httpx

from services.job_agent.agents.comp_router import (
    ROUTE_PATH_A,
    ROUTE_PATH_B,
    ROUTE_PATH_C,
    ROUTE_STRETCH,
    ROUTE_UNDISCLOSED,
)
from services.job_agent.db import (
    _load_json_list,
    _parse_iso_utc,
    connect,
    get_skill_mastery,
    init_db,
    list_skill_mastery,
    upsert_skill_mastery,
)
from services.job_agent.discord_bot.digest import (
    COLOR_CAUTION,
    COLOR_PATH_A,
    COLOR_UNDISCLOSED,
    MAX_EMBED_CHARS,
    MAX_FIELD_CHARS,
    _embed_char_count,
    _truncate,
    send_discord_embeds,
)
from services.job_agent.profile_sync import save_versioned_profile
from services.job_agent.schemas import (
    GrowthDefenseGrade,
    GrowthDefenseQuestions,
    WeeklyGrowthSprint,
)
from services.private_llm.client import PrivateLLMClient, extra_body_for, resolve_llm_target

DEFAULT_MODEL_ID = "Qwen/Qwen3-14B-AWQ"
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

    skill_rows = list_skill_mastery(db_path)
    retention_due: list[str] = []
    in_progress_skills: list[str] = []
    for sr in skill_rows:
        st = sr.get("status")
        if st == "in_progress":
            in_progress_skills.append(str(sr["skill_name"]))
        elif st == "tested":
            due_dt = _parse_iso_utc(sr.get("retention_due_at"))
            if due_dt is not None and due_dt <= ref_now:
                retention_due.append(str(sr["skill_name"]))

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
    return {
        "top_missing_skills": top_missing_skills,
        "funnel": funnel,
        "retention_due": retention_due,
        "in_progress_skills": in_progress_skills,
    }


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
    fields = [
        {"name": "7-Day Funnel", "value": _truncate(funnel_val, MAX_FIELD_CHARS), "inline": False},
        {"name": "Top Missing Skills (14d)", "value": _truncate(gaps_val, MAX_FIELD_CHARS), "inline": False},
        {"name": "Next-Week Learning Sprint", "value": _truncate(sprint_val, MAX_FIELD_CHARS), "inline": False},
    ]
    retention_due = metrics.get("retention_due") or []
    if retention_due:
        due_lines = "\n".join(f"• **{s}** — run `/growth action:retain skill:{s}`" for s in retention_due[:6])
        fields.append({"name": "⏰ Retention Checks Due", "value": _truncate(due_lines, MAX_FIELD_CHARS), "inline": False})

    embed: dict[str, Any] = {
        "title": "📈 Weekly Growth Review & Next-Week Sprint",
        "color": COLOR_UNDISCLOSED,
        "fields": fields,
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
    llm_url, resolved_model = resolve_llm_target(src_env, prefer_batch=True, model_id=model_id)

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
        base_url=llm_url,
        api_key=src_env.get("PRIVATE_LLM_API_KEY") or src_env.get("OPENAI_API_KEY"),
        max_concurrency=2,
    )
    try:
        raw = await client.complete_json(
            model=resolved_model,
            messages=messages,
            schema=WeeklyGrowthSprint,
            temperature=0.2,
            max_tokens=700,
            extra_body=extra_body_for(resolved_model),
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


_GITHUB_TARGET_RE = re.compile(
    r"^https://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?"
    r"(?:/(?:commit|tree)/([A-Za-z0-9._/-]{1,80}))?/?$"
)
_UNSAFE_SHELL_RE = re.compile(r"[;&|`$><\\()'\"\s]")
_REL_PATH_RE = re.compile(r"^[A-Za-z0-9_./-]+$")
_SKIP_DIRS = frozenset({".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache"})
_DEFENSE_PASS_SCORE = 80
_RETENTION_DAYS = 14


def _validate_rel_path(target_path: str) -> str:
    raw = (target_path or "").strip().replace("\\", "/")
    if not raw:
        return ""
    if raw.startswith(("/", "-")) or ":" in raw:
        raise ValueError("Invalid target_path: must be a safe relative path inside the repository.")
    clean = raw.strip("/")
    if not clean or clean.startswith("-") or ".." in clean.split("/") or _UNSAFE_SHELL_RE.search(clean) or not _REL_PATH_RE.match(clean):
        raise ValueError("Invalid target_path: must be a safe relative path inside the repository.")
    return clean


def parse_github_repo_target(repo_url: str, target_path: str = "") -> tuple[str, str, str]:
    """Validate and normalize a public HTTPS GitHub repo/commit/tree URL and optional relative path."""
    raw = (repo_url or "").strip()
    if not raw or _UNSAFE_SHELL_RE.search(raw):
        raise ValueError("Invalid GitHub URL: only clean public https://github.com/<owner>/<repo> URLs are allowed.")
    m = _GITHUB_TARGET_RE.match(raw)
    if not m:
        raise ValueError("Invalid GitHub URL: expected https://github.com/<owner>/<repo> (or /tree/<ref> or /commit/<sha>).")
    owner, repo, ref = m.group(1), m.group(2), (m.group(3) or "").strip("/")
    for part in (owner, repo):
        if part in (".", "..") or part.startswith("-") or ".." in part:
            raise ValueError("Invalid GitHub owner or repository name.")
    if ref and (ref.startswith("-") or ".." in ref or _UNSAFE_SHELL_RE.search(ref)):
        raise ValueError("Invalid GitHub ref or commit SHA.")
    clean_path = _validate_rel_path(target_path)
    return f"https://github.com/{owner}/{repo}.git", ref, clean_path


def _collect_code_snippet(target: Path, max_chars: int = 6000) -> str:
    if target.is_file():
        files = [target] if target.suffix.lower() in (".py", ".sql") else []
    else:
        all_files = [
            p
            for p in target.rglob("*")
            if p.is_file()
            and p.suffix.lower() in (".py", ".sql")
            and not any(part in _SKIP_DIRS for part in p.parts)
        ]
        files = sorted(
            all_files,
            key=lambda p: (1 if (p.name.startswith("test_") or p.name.endswith("_test.py")) else 0, str(p)),
        )
    chunks: list[str] = []
    used = 0
    for f in files:
        try:
            text = f.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        block = f"# === {f.name} ===\n{text}\n"
        if used + len(block) > max_chars:
            remaining = max_chars - used
            if remaining > 80:
                chunks.append(block[:remaining])
            break
        chunks.append(block)
        used += len(block)
    return "\n".join(chunks)[:max_chars]


def run_sandbox_pytest(
    repo_url: str,
    target_path: str = "",
    *,
    timeout_s: int = 45,
    local_repo_dir: str | None = None,
) -> dict[str, Any]:
    """Clone (or copy in tests) a repo into an isolated temp dir, run pytest, and return code snippet."""
    clone_url, ref, clean_path = parse_github_repo_target(repo_url, target_path)
    with tempfile.TemporaryDirectory() as tmp_dir:
        workdir = Path(tmp_dir) / "repo"
        if local_repo_dir is not None:
            shutil.copytree(
                local_repo_dir,
                workdir,
                ignore=shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache"),
            )
            commit_sha = ""
            if (workdir / ".git").exists():
                rev = subprocess.run(
                    ["git", "-C", str(workdir), "rev-parse", "HEAD"],
                    shell=False,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                commit_sha = (rev.stdout or "").strip() if rev.returncode == 0 else ""
        else:
            if ref:
                subprocess.run(["git", "init", str(workdir)], shell=False, check=True, capture_output=True, text=True, timeout=15)
                subprocess.run(["git", "-C", str(workdir), "remote", "add", "origin", clone_url], shell=False, check=True, capture_output=True, text=True, timeout=15)
                fetch = subprocess.run(
                    ["git", "-C", str(workdir), "fetch", "--depth", "1", "origin", ref],
                    shell=False,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                if fetch.returncode == 0:
                    subprocess.run(["git", "-C", str(workdir), "checkout", "FETCH_HEAD"], shell=False, check=True, capture_output=True, text=True, timeout=15)
                else:
                    shutil.rmtree(workdir, ignore_errors=True)
                    subprocess.run(["git", "clone", clone_url, str(workdir)], shell=False, check=True, capture_output=True, text=True, timeout=timeout_s)
                    subprocess.run(["git", "-C", str(workdir), "checkout", ref], shell=False, check=True, capture_output=True, text=True, timeout=15)
            else:
                subprocess.run(
                    ["git", "clone", "--depth", "1", clone_url, str(workdir)],
                    shell=False,
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
            rev = subprocess.run(
                ["git", "-C", str(workdir), "rev-parse", "HEAD"],
                shell=False,
                capture_output=True,
                text=True,
                timeout=10,
            )
            commit_sha = (rev.stdout or "").strip() if rev.returncode == 0 else ""

        root_resolved = workdir.resolve()
        target = (root_resolved / clean_path).resolve() if clean_path else root_resolved
        if not target.is_relative_to(root_resolved):
            raise ValueError("Resolved target_path escapes repository root.")
        if not target.exists():
            return {
                "passed": False,
                "exit_code": 2,
                "commit_sha": commit_sha,
                "repo_url": repo_url.strip(),
                "target_path": clean_path,
                "summary": f"Path not found in repository: `{clean_path}`.",
                "code_snippet": "",
            }

        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(target)],
            cwd=str(root_resolved),
            shell=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        passed = proc.returncode == 0
        if proc.returncode == 5:
            summary = "No pytest tests collected — add at least one test_*.py file."
        else:
            summary = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[:2000] or f"pytest exited with code {proc.returncode}"
        return {
            "passed": passed,
            "exit_code": proc.returncode,
            "commit_sha": commit_sha,
            "repo_url": repo_url.strip(),
            "target_path": clean_path,
            "summary": summary,
            "code_snippet": _collect_code_snippet(target) if passed else "",
        }


def build_growth_promotion_components(skill_row_id: int) -> list[dict[str, Any]]:
    """Build Promote / Keep Practicing Discord button row for a retained skill."""
    return [
        {
            "type": 1,
            "components": [
                {
                    "type": 2,
                    "style": 3,
                    "label": "Promote to profile.json",
                    "custom_id": f"growth_promote:{skill_row_id}",
                },
                {
                    "type": 2,
                    "style": 2,
                    "label": "Keep Practicing",
                    "custom_id": f"growth_keep:{skill_row_id}",
                },
            ],
        }
    ]


def promote_mastered_skill(
    db_path: str | None,
    profile_path: str | Path,
    *,
    skill_name: str | None = None,
    row_id: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Promote a retained skill into versioned profile.json with a grounded verification claim."""
    row = get_skill_mastery(db_path, skill_name=skill_name, row_id=row_id)
    if row is None:
        return {"ok": False, "error": "Skill not found in skill_mastery."}
    if row.get("status") != "retained":
        return {
            "ok": False,
            "skill": row["skill_name"],
            "status": row.get("status"),
            "error": f"Skill `{row['skill_name']}` is `{row.get('status')}`, not `retained`. Pass Gates 1–3 before promoting.",
        }

    prof_file = Path(profile_path)
    if not prof_file.is_file():
        return {"ok": False, "skill": row["skill_name"], "error": f"Profile file not found: {prof_file}"}

    old_profile = json.loads(prof_file.read_text(encoding="utf-8"))
    updated = dict(old_profile)
    skills = [str(s) for s in (old_profile.get("skills") or [])]
    if not any(s.strip().lower() == row["skill_name"].lower() for s in skills):
        skills.append(row["skill_name"])
    updated["skills"] = skills

    slug = re.sub(r"[^a-z0-9]+", "_", str(row["skill_key"])).strip("_") or "skill"
    claim_id = f"growth_{slug}"
    sha_short = (str(row.get("commit_sha") or "").strip()[:7]) or "verified"
    repo_disp = str(row.get("repo_url") or "GitHub").strip()
    claim_entry = {
        "id": claim_id,
        "category": "verified_skill",
        "text": f"Verified {row['skill_name']} via automated pytest suite and code defense ({repo_disp} @ {sha_short}).",
    }
    claims = [c for c in (old_profile.get("claims") or []) if not (isinstance(c, Mapping) and c.get("id") == claim_id)]
    claims.append(claim_entry)
    updated["claims"] = claims

    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    new_ver = save_versioned_profile(prof_file, old_profile, updated, now=ref_now)
    upsert_skill_mastery(
        db_path,
        row["skill_name"],
        {"status": "promoted", "promoted_at": ref_now.isoformat()},
        now=ref_now,
    )
    return {
        "ok": True,
        "skill": row["skill_name"],
        "profile_version": new_ver,
        "claim_id": claim_id,
    }


async def _call_growth_llm_json(
    schema: type[Any],
    messages: list[dict[str, str]],
    *,
    llm_client: PrivateLLMClient | None,
    model_id: str | None,
    env: Mapping[str, str],
    max_tokens: int = 600,
) -> Any:
    llm_url, resolved_model = resolve_llm_target(env, prefer_batch=False, model_id=model_id)
    owns_llm = llm_client is None
    client = llm_client or PrivateLLMClient(
        base_url=llm_url or None,
        api_key=env.get("PRIVATE_LLM_API_KEY") or env.get("OPENAI_API_KEY"),
        max_concurrency=2,
    )
    try:
        raw = await client.complete_json(
            model=resolved_model,
            messages=messages,
            schema=schema,
            temperature=0.2,
            max_tokens=max_tokens,
            extra_body=extra_body_for(resolved_model),
        )
        return schema.model_validate_json(raw)
    finally:
        if owns_llm:
            await client.aclose()


async def _maybe_await(res: Any) -> Any:
    return await res if inspect.isawaitable(res) else res


async def handle_growth_command(
    options: Mapping[str, Any],
    *,
    db_path: str = "./data/job_agent.db",
    profile_path: str | Path = "./config/profile.json",
    sandbox_runner: Callable[[str, str], Any] | None = None,
    model_id: str | None = None,
    llm_client: PrivateLLMClient | None = None,
    env: Mapping[str, str] | None = None,
    on_saved: Callable[[], Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Handle /growth sub-actions: status, submit (Gate 1), defend (Gate 2/3), retain (Gate 3), promote (Gate 4)."""
    init_db(db_path)
    src_env = env if env is not None else os.environ
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)

    action = str(options.get("action") or "status").strip().lower()
    skill = " ".join(str(options.get("skill") or "").split()).strip()
    repo = str(options.get("repo") or "").strip()
    target_path = str(options.get("path") or "").strip()
    answer = str(options.get("answer") or "").strip()

    if action == "status":
        rows = list_skill_mastery(db_path)
        metrics = collect_growth_metrics(db_path, now=ref_now)
        lines: list[str] = []
        for r in rows[:15]:
            st = str(r.get("status") or "not_started")
            due_dt = _parse_iso_utc(r.get("retention_due_at"))
            due_note = ""
            if st == "tested" and due_dt is not None:
                due_note = " — ⏰ Retention Due" if due_dt <= ref_now else f" (retain on {due_dt.date().isoformat()})"
            score_note = f" | def `{r['defense_score']}%`" if r.get("defense_score") is not None else ""
            lines.append(f"• **{r['skill_name']}**: `{st}`{score_note}{due_note}")
        gaps = ", ".join(f"{g['skill']} ({g['count']}x)" for g in metrics["top_missing_skills"][:5]) or "None logged"
        embed = {
            "title": "🎯 Skill Mastery & #growth Status",
            "color": COLOR_UNDISCLOSED,
            "fields": [
                {"name": "Tracked Skills", "value": _truncate("\n".join(lines) or "No skills submitted yet. Run `/growth action:submit skill:<name> repo:<github_url>`.", MAX_FIELD_CHARS), "inline": False},
                {"name": "Top 14d Job Market Gaps", "value": _truncate(gaps, MAX_FIELD_CHARS), "inline": False},
            ],
        }
        return {"ok": True, "action": "status", "content": "", "embeds": [embed], "components": None, "tracked_count": len(rows)}

    if not skill:
        return {"ok": False, "action": action, "content": f"⚠️ `skill` is required for `/growth action:{action}`.", "embeds": None, "components": None}

    if action == "submit":
        if not repo:
            return {"ok": False, "action": "submit", "content": "⚠️ `repo` (public `https://github.com/...`) is required for `submit`.", "embeds": None, "components": None}
        try:
            parse_github_repo_target(repo, target_path)
        except ValueError as exc:
            return {"ok": False, "action": "submit", "content": f"⚠️ {exc}", "embeds": None, "components": None}

        if sandbox_runner is not None:
            res = await _maybe_await(sandbox_runner(repo, target_path))
        else:
            # shortcut: local fallback when Modal sandbox_runner isn't injected; Modal uses secretless run_growth_sandbox.
            res = run_sandbox_pytest(repo, target_path)

        if not res.get("passed"):
            upsert_skill_mastery(
                db_path,
                skill,
                {
                    "status": "in_progress",
                    "repo_url": repo,
                    "target_path": res.get("target_path") or target_path,
                    "commit_sha": res.get("commit_sha") or "",
                    "gate1_passed": False,
                    "gate1_summary": str(res.get("summary") or "")[:2000],
                },
                now=ref_now,
            )
            if on_saved is not None:
                await _maybe_await(on_saved())
            return {
                "ok": False,
                "action": "submit",
                "gate1_passed": False,
                "content": f"❌ **Gate 1 failed for `{skill}`** (exit `{res.get('exit_code')}`):\n```\n{str(res.get('summary') or '')[:1200]}\n```",
                "embeds": None,
                "components": None,
            }

        snippet = str(res.get("code_snippet") or "")
        q_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a strict technical interviewer. Return JSON matching GrowthDefenseQuestions "
                    "with exactly 3 concise, specific code-defense questions referencing actual functions, "
                    "edge cases, or design choices in the candidate's code."
                ),
            },
            {
                "role": "user",
                "content": f"Skill: {skill}\nCode:\n{snippet[:5000] or '(tests passed; no source snippet)'}",
            },
        ]
        q_obj: GrowthDefenseQuestions = await _call_growth_llm_json(
            GrowthDefenseQuestions, q_msgs, llm_client=llm_client, model_id=model_id, env=src_env, max_tokens=450
        )
        upsert_skill_mastery(
            db_path,
            skill,
            {
                "status": "in_progress",
                "repo_url": repo,
                "target_path": res.get("target_path") or target_path,
                "commit_sha": res.get("commit_sha") or "",
                "gate1_passed": True,
                "gate1_summary": str(res.get("summary") or "")[:2000],
                "code_snippet": snippet[:6000],
                "defense_questions_json": json.dumps(q_obj.questions, ensure_ascii=False),
            },
            now=ref_now,
        )
        if on_saved is not None:
            await _maybe_await(on_saved())
        q_lines = "\n".join(f"**Q{i}.** {q}" for i, q in enumerate(q_obj.questions, 1))
        embed = {
            "title": f"✅ Gate 1 Passed — {skill}",
            "color": COLOR_PATH_A,
            "fields": [
                {"name": "Pytest Result", "value": _truncate(str(res.get("summary") or "Passed"), MAX_FIELD_CHARS), "inline": False},
                {"name": "Gate 2 — Adversarial Code Defense", "value": _truncate(f"{q_lines}\n\nReply with `/growth action:defend skill:{skill} answer:<your explanation>`", MAX_FIELD_CHARS), "inline": False},
            ],
        }
        return {"ok": True, "action": "submit", "gate1_passed": True, "questions": q_obj.questions, "content": "", "embeds": [embed], "components": None}

    if action == "defend":
        if not answer:
            return {"ok": False, "action": "defend", "content": "⚠️ `answer` is required for `defend`.", "embeds": None, "components": None}
        row = get_skill_mastery(db_path, skill_name=skill)
        if row is None or not row.get("gate1_passed"):
            return {"ok": False, "action": "defend", "content": f"ℹ️ Pass Gate 1 first via `/growth action:submit skill:{skill} repo:<github_url>`.", "embeds": None, "components": None}

        is_retention = row.get("status") == "tested" and bool(str(row.get("retention_question") or "").strip())
        if is_retention:
            questions_text = str(row["retention_question"])
        elif row.get("status") == "in_progress" and (row.get("defense_questions") or []):
            questions_text = "\n".join(f"{i}. {q}" for i, q in enumerate(row["defense_questions"], 1))
        else:
            return {
                "ok": False,
                "action": "defend",
                "content": f"ℹ️ `{skill}` is currently `{row.get('status')}`. Run `retain` when due or `submit` a new commit.",
                "embeds": None,
                "components": None,
            }

        g_msgs = [
            {
                "role": "system",
                "content": (
                    "You are a strict technical interviewer grading a candidate's code defense. "
                    "Return JSON matching GrowthDefenseGrade (score 0-100, passed=true iff score>=80). "
                    "Require concrete reasoning tied to the code and edge cases; penalize vague fluff."
                ),
            },
            {
                "role": "user",
                "content": f"Skill: {skill}\nQuestions:\n{questions_text}\n\nCode:\n{str(row.get('code_snippet') or '')[:4000]}\n\nCandidate Answer:\n{answer[:3000]}",
            },
        ]
        grade: GrowthDefenseGrade = await _call_growth_llm_json(
            GrowthDefenseGrade, g_msgs, llm_client=llm_client, model_id=model_id, env=src_env, max_tokens=450
        )
        passed = grade.score >= _DEFENSE_PASS_SCORE

        if is_retention:
            new_status = "retained" if passed else "tested"
            saved = upsert_skill_mastery(
                db_path,
                skill,
                {"status": new_status, "retention_score": grade.score, "defense_feedback": grade.feedback},
                now=ref_now,
            )
            if on_saved is not None:
                await _maybe_await(on_saved())
            if passed:
                sha_short = (str(saved.get("commit_sha") or "")[:7]) or "verified"
                embed = {
                    "title": f"🎓 Gate 4 Ready — Promote `{skill}`?",
                    "color": COLOR_PATH_A,
                    "fields": [
                        {"name": "Retention Defense", "value": f"Score: `{grade.score}/100`\n{grade.feedback}", "inline": False},
                        {"name": "Grounded Claim Preview", "value": _truncate(f"Verified {skill} via automated pytest suite and code defense ({saved.get('repo_url')} @ {sha_short}).", MAX_FIELD_CHARS), "inline": False},
                    ],
                }
                return {
                    "ok": True,
                    "action": "defend",
                    "gate": "retention",
                    "passed": True,
                    "score": grade.score,
                    "content": "",
                    "embeds": [embed],
                    "components": build_growth_promotion_components(int(saved["id"])),
                }
            return {
                "ok": False,
                "action": "defend",
                "gate": "retention",
                "passed": False,
                "score": grade.score,
                "content": f"❌ **Gate 3 retention not passed (`{grade.score}/100`, need >= 80):** {grade.feedback}",
                "embeds": None,
                "components": None,
            }

        due_iso = (ref_now + timedelta(days=_RETENTION_DAYS)).isoformat()
        updates: dict[str, Any] = {
            "status": "tested" if passed else "in_progress",
            "defense_score": grade.score,
            "defense_feedback": grade.feedback,
        }
        if passed:
            updates["retention_due_at"] = due_iso
        upsert_skill_mastery(db_path, skill, updates, now=ref_now)
        if on_saved is not None:
            await _maybe_await(on_saved())
        if passed:
            return {
                "ok": True,
                "action": "defend",
                "gate": "defense",
                "passed": True,
                "score": grade.score,
                "retention_due_at": due_iso,
                "content": f"✅ **Gate 2 passed for `{skill}` (`{grade.score}/100`)!**\n{grade.feedback}\n\n⏳ Delayed retention check unlocks on `{(ref_now + timedelta(days=_RETENTION_DAYS)).date().isoformat()}` (`14` days).",
                "embeds": None,
                "components": None,
            }
        return {
            "ok": False,
            "action": "defend",
            "gate": "defense",
            "passed": False,
            "score": grade.score,
            "content": f"❌ **Gate 2 not passed (`{grade.score}/100`, need >= 80):** {grade.feedback}",
            "embeds": None,
            "components": None,
        }

    if action == "retain":
        row = get_skill_mastery(db_path, skill_name=skill)
        if row is None or row.get("status") != "tested":
            st = row.get("status") if row else "not_started"
            return {"ok": False, "action": "retain", "content": f"ℹ️ `{skill}` is `{st}`. Pass Gates 1–2 first.", "embeds": None, "components": None}
        due_dt = _parse_iso_utc(row.get("retention_due_at"))
        if due_dt is not None and ref_now < due_dt:
            days_left = max(1, (due_dt - ref_now).days)
            return {
                "ok": False,
                "action": "retain",
                "locked": True,
                "content": f"⏳ Retention check for `{skill}` unlocks on `{due_dt.date().isoformat()}` ({days_left} day(s) left).",
                "embeds": None,
                "components": None,
            }
        r_msgs = [
            {
                "role": "system",
                "content": (
                    "Return JSON matching GrowthDefenseQuestions with exactly 1 cold bug-hunt or edge-case "
                    "scenario question testing retained mastery of the skill without looking at notes."
                ),
            },
            {
                "role": "user",
                "content": f"Skill: {skill}\nPrior Code:\n{str(row.get('code_snippet') or '')[:3500]}",
            },
        ]
        r_obj: GrowthDefenseQuestions = await _call_growth_llm_json(
            GrowthDefenseQuestions, r_msgs, llm_client=llm_client, model_id=model_id, env=src_env, max_tokens=300
        )
        ret_q = r_obj.questions[0]
        upsert_skill_mastery(db_path, skill, {"retention_question": ret_q}, now=ref_now)
        if on_saved is not None:
            await _maybe_await(on_saved())
        embed = {
            "title": f"🧠 Gate 3 Cold Retention Check — {skill}",
            "color": COLOR_CAUTION,
            "fields": [
                {"name": "Challenge", "value": _truncate(f"{ret_q}\n\nReply with `/growth action:defend skill:{skill} answer:<your response>`", MAX_FIELD_CHARS), "inline": False},
            ],
        }
        return {"ok": True, "action": "retain", "question": ret_q, "content": "", "embeds": [embed], "components": None}

    if action == "promote":
        res = promote_mastered_skill(db_path, profile_path, skill_name=skill, now=ref_now)
        if not res.get("ok"):
            return {"ok": False, "action": "promote", "content": f"ℹ️ {res.get('error')}", "embeds": None, "components": None}
        if on_saved is not None:
            await _maybe_await(on_saved())
        return {
            "ok": True,
            "action": "promote",
            **res,
            "content": f"✅ Promoted **{res['skill']}** to `profile.json` (`v{res['profile_version']}`) with grounded claim `{res['claim_id']}`.",
            "embeds": None,
            "components": None,
        }

    return {"ok": False, "action": action, "content": f"⚠️ Unsupported `/growth` action: `{action}`.", "embeds": None, "components": None}
