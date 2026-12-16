from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from services.job_agent.filters.rules import is_local_location
from services.job_agent.schemas import NormalizedJob


def default_db_path() -> str:
    """Resolve SQLite DB path from JOB_AGENT_DB_PATH or default local ./data/job_agent.db."""
    return os.environ.get("JOB_AGENT_DB_PATH", "").strip() or "./data/job_agent.db"


def connect(db_path: str | None = None) -> sqlite3.Connection:
    """Open SQLite connection configured safely for local or Modal network volumes."""
    resolved = db_path or default_db_path()
    Path(resolved).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    # DELETE journal avoids .db-wal desync on network-mounted Modal Volumes.
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


_STAGE2_JOB_COLUMNS = (
    ("auth_tag", "TEXT"),
    ("rule_flags", "TEXT NOT NULL DEFAULT '[]'"),
    ("eligible", "INTEGER"),
    ("prerank_score", "REAL"),
    ("shortlisted", "INTEGER NOT NULL DEFAULT 0"),
    ("processed_at", "TEXT"),
)


def init_db(db_path: str | None = None) -> None:
    """Create Stage 1-5 tables, indexes, and migrate missing job columns."""
    conn = connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                external_id TEXT NOT NULL,
                external_key TEXT NOT NULL UNIQUE,
                url TEXT NOT NULL,
                company TEXT NOT NULL,
                title TEXT NOT NULL,
                location TEXT NOT NULL DEFAULT '',
                is_remote INTEGER NOT NULL DEFAULT 0,
                description TEXT NOT NULL DEFAULT '',
                content_hash TEXT NOT NULL,
                raw_salary_text TEXT,
                published_at TEXT,
                created_at TEXT NOT NULL,
                auth_tag TEXT,
                rule_flags TEXT NOT NULL DEFAULT '[]',
                eligible INTEGER,
                prerank_score REAL,
                shortlisted INTEGER NOT NULL DEFAULT 0,
                processed_at TEXT
            );

            CREATE TABLE IF NOT EXISTS job_snapshots (
                job_id INTEGER PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                company_title_key TEXT NOT NULL,
                first_seen_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                times_seen INTEGER NOT NULL DEFAULT 1,
                repost_count INTEGER NOT NULL DEFAULT 0,
                is_active INTEGER NOT NULL DEFAULT 1
            );

            CREATE INDEX IF NOT EXISTS idx_snapshots_ctk
                ON job_snapshots(company_title_key);

            CREATE TABLE IF NOT EXISTS companies (
                slug TEXT NOT NULL,
                name TEXT NOT NULL,
                ats_type TEXT NOT NULL,
                sector TEXT NOT NULL DEFAULT 'general',
                last_polled_at TEXT,
                PRIMARY KEY (ats_type, slug)
            );

            CREATE TABLE IF NOT EXISTS evaluations (
                job_id INTEGER PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                trust_score INTEGER NOT NULL,
                trust_category TEXT NOT NULL,
                caution_trust INTEGER NOT NULL DEFAULT 0,
                red_flags TEXT NOT NULL DEFAULT '[]',
                fit_score INTEGER,
                auth_tag TEXT,
                route TEXT NOT NULL,
                safe_comp_label TEXT NOT NULL,
                path_b_signals TEXT NOT NULL DEFAULT '[]',
                missing_skills TEXT NOT NULL DEFAULT '[]',
                rationale TEXT NOT NULL DEFAULT '',
                disclosed_salary_text TEXT,
                profile_version INTEGER,
                human_flag TEXT,
                posted_to_discord INTEGER NOT NULL DEFAULT 0,
                evaluated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS drafts (
                job_id INTEGER PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                bullets_json TEXT NOT NULL DEFAULT '[]',
                outreach_message TEXT NOT NULL DEFAULT '',
                linkedin_search_query TEXT NOT NULL DEFAULT '',
                tailored_summary TEXT NOT NULL DEFAULT '',
                grounding_retries INTEGER NOT NULL DEFAULT 0,
                dropped_bullets INTEGER NOT NULL DEFAULT 0,
                grounding_failed INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS applications (
                job_id INTEGER PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                status TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS outreach_contacts (
                job_id INTEGER PRIMARY KEY REFERENCES jobs(id) ON DELETE CASCADE,
                company TEXT NOT NULL,
                target_role TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'drafted',
                sent_at TEXT,
                day5_reminded INTEGER NOT NULL DEFAULT 0,
                day12_reminded INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS chat_turns (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                channel_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_chat_turns_channel
                ON chat_turns(channel_id, id);

            CREATE TABLE IF NOT EXISTS skill_mastery (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                skill_key TEXT NOT NULL UNIQUE,
                skill_name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'not_started',
                repo_url TEXT NOT NULL DEFAULT '',
                target_path TEXT NOT NULL DEFAULT '',
                commit_sha TEXT NOT NULL DEFAULT '',
                gate1_passed INTEGER NOT NULL DEFAULT 0,
                gate1_summary TEXT NOT NULL DEFAULT '',
                code_snippet TEXT NOT NULL DEFAULT '',
                defense_questions_json TEXT NOT NULL DEFAULT '[]',
                defense_score INTEGER,
                defense_feedback TEXT NOT NULL DEFAULT '',
                retention_due_at TEXT,
                retention_question TEXT NOT NULL DEFAULT '',
                retention_score INTEGER,
                promoted_at TEXT,
                updated_at TEXT NOT NULL
            );
            """
        )
        existing_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(jobs)").fetchall()
        }
        for col_name, col_def in _STAGE2_JOB_COLUMNS:
            if col_name not in existing_cols:
                conn.execute(f"ALTER TABLE jobs ADD COLUMN {col_name} {col_def}")
        eval_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(evaluations)").fetchall()
        }
        if "profile_version" not in eval_cols:
            conn.execute("ALTER TABLE evaluations ADD COLUMN profile_version INTEGER")
        if "human_flag" not in eval_cols:
            conn.execute("ALTER TABLE evaluations ADD COLUMN human_flag TEXT")
        draft_cols = {
            row["name"] for row in conn.execute("PRAGMA table_info(drafts)").fetchall()
        }
        if "tailored_summary" not in draft_cols:
            conn.execute("ALTER TABLE drafts ADD COLUMN tailored_summary TEXT NOT NULL DEFAULT ''")
        conn.commit()
    finally:
        conn.close()


def company_title_hash(company: str, title: str) -> str:
    """Return canonical sha256 fingerprint for a company + job title pair."""
    raw = f"{company.lower().strip()}|{title.lower().strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def upsert_jobs(
    jobs: list[NormalizedJob],
    db_path: str | None = None,
    now: datetime | None = None,
) -> dict[str, int]:
    """Insert new jobs, update seen counts, and flag >14-day reposts."""
    now = now or datetime.now(timezone.utc)
    now_iso = now.isoformat()
    stats = {"fetched": len(jobs), "new": 0, "updated": 0, "reposts": 0}

    conn = connect(db_path)
    try:
        cur = conn.cursor()
        for job in jobs:
            external_key = f"{job.source}:{job.external_id}"
            ctk = company_title_hash(job.company, job.title)
            content_hash = hashlib.sha256(job.description.encode("utf-8")).hexdigest()

            existing = cur.execute(
                "SELECT id FROM jobs WHERE external_key = ?",
                (external_key,),
            ).fetchone()

            if existing is not None:
                cur.execute(
                    """
                    UPDATE job_snapshots
                    SET last_seen_at = ?, times_seen = times_seen + 1, is_active = 1
                    WHERE job_id = ?
                    """,
                    (now_iso, existing["id"]),
                )
                stats["updated"] += 1
                continue

            prior = cur.execute(
                """
                SELECT MAX(repost_count) AS max_repost, MIN(first_seen_at) AS earliest_seen
                FROM job_snapshots
                WHERE company_title_key = ?
                """,
                (ctk,),
            ).fetchone()

            repost_count = 0
            if prior["earliest_seen"] is not None:
                earliest_dt = datetime.fromisoformat(prior["earliest_seen"])
                if earliest_dt.tzinfo is None:
                    earliest_dt = earliest_dt.replace(tzinfo=timezone.utc)
                if (now - earliest_dt) > timedelta(days=14):
                    repost_count = (prior["max_repost"] or 0) + 1
                    stats["reposts"] += 1

            cur.execute(
                """
                INSERT INTO jobs (
                    source, external_id, external_key, url, company, title,
                    location, is_remote, description, content_hash,
                    raw_salary_text, published_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.source,
                    job.external_id,
                    external_key,
                    job.url,
                    job.company,
                    job.title,
                    job.location,
                    int(job.is_remote),
                    job.description,
                    content_hash,
                    job.raw_salary_text,
                    job.published_at,
                    now_iso,
                ),
            )
            job_id = cur.lastrowid
            cur.execute(
                """
                INSERT INTO job_snapshots (
                    job_id, company_title_key, first_seen_at, last_seen_at,
                    times_seen, repost_count, is_active
                ) VALUES (?, ?, ?, ?, 1, ?, 1)
                """,
                (job_id, ctk, now_iso, now_iso, repost_count),
            )
            stats["new"] += 1

        conn.commit()
    finally:
        conn.close()

    return stats


def record_company_polls(
    companies: list[dict],
    db_path: str | None = None,
    now: datetime | None = None,
) -> None:
    """Upsert polled company metadata and last_polled_at timestamps."""
    if not companies:
        return
    now_iso = (now or datetime.now(timezone.utc)).isoformat()
    conn = connect(db_path)
    try:
        conn.executemany(
            """
            INSERT INTO companies (slug, name, ats_type, sector, last_polled_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(ats_type, slug) DO UPDATE SET
                name = excluded.name,
                sector = excluded.sector,
                last_polled_at = excluded.last_polled_at
            """,
            [
                (
                    c["slug"],
                    c["name"],
                    c["ats_type"],
                    c.get("sector", "general"),
                    now_iso,
                )
                for c in companies
            ],
        )
        conn.commit()
    finally:
        conn.close()


def _parse_iso_utc(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


def fetch_unprocessed_shortlisted(
    db_path: str | None = None,
    limit: int = 40,
    now: datetime | None = None,
) -> list[dict[str, Any]]:
    """Return shortlisted jobs not yet scored by Stage 5, with longitudinal snapshot metadata."""
    now = now or datetime.now(timezone.utc)
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT j.id, j.source, j.external_id, j.url, j.company, j.title,
                   j.location, j.is_remote, j.description, j.raw_salary_text,
                   j.published_at, j.created_at, j.auth_tag, j.rule_flags,
                   j.prerank_score,
                   COALESCE(s.repost_count, 0) AS repost_count,
                   COALESCE(s.times_seen, 1) AS times_seen,
                   s.first_seen_at
            FROM jobs j
            LEFT JOIN job_snapshots s ON j.id = s.job_id
            WHERE j.shortlisted = 1 AND j.processed_at IS NULL
            ORDER BY COALESCE(j.prerank_score, 0) DESC, j.id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        conn.close()

    items: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        try:
            item["rule_flags"] = json.loads(item.get("rule_flags") or "[]")
        except ValueError:
            item["rule_flags"] = []
        anchor = (
            _parse_iso_utc(item.get("published_at"))
            or _parse_iso_utc(item.get("first_seen_at"))
            or _parse_iso_utc(item.get("created_at"))
        )
        item["days_open"] = max(0, (now - anchor).days) if anchor is not None else 0
        items.append(item)
    return items


def save_evaluations_and_drafts(
    db_path: str,
    records: list[dict[str, Any]],
    now: datetime | None = None,
) -> None:
    """Persist Stage 5 evaluations + optional grounded drafts and mark jobs.processed_at."""
    if not records:
        return
    now_iso = (now or datetime.now(timezone.utc)).isoformat()
    conn = connect(db_path)
    try:
        for rec in records:
            job_id = int(rec["job_id"])
            conn.execute(
                """
                INSERT INTO evaluations (
                    job_id, trust_score, trust_category, caution_trust, red_flags,
                    fit_score, auth_tag, route, safe_comp_label, path_b_signals,
                    missing_skills, rationale, disclosed_salary_text, profile_version,
                    posted_to_discord, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    trust_score = excluded.trust_score,
                    trust_category = excluded.trust_category,
                    caution_trust = excluded.caution_trust,
                    red_flags = excluded.red_flags,
                    fit_score = excluded.fit_score,
                    auth_tag = excluded.auth_tag,
                    route = excluded.route,
                    safe_comp_label = excluded.safe_comp_label,
                    path_b_signals = excluded.path_b_signals,
                    missing_skills = excluded.missing_skills,
                    rationale = excluded.rationale,
                    disclosed_salary_text = excluded.disclosed_salary_text,
                    profile_version = excluded.profile_version,
                    evaluated_at = excluded.evaluated_at
                """,
                (
                    job_id,
                    int(rec["trust_score"]),
                    str(rec["trust_category"]),
                    int(bool(rec.get("caution_trust", False))),
                    json.dumps(rec.get("red_flags") or [], ensure_ascii=False),
                    rec.get("fit_score"),
                    rec.get("auth_tag"),
                    str(rec["route"]),
                    str(rec["safe_comp_label"]),
                    json.dumps(rec.get("path_b_signals") or [], ensure_ascii=False),
                    json.dumps(rec.get("missing_skills") or [], ensure_ascii=False),
                    str(rec.get("rationale") or ""),
                    rec.get("disclosed_salary_text"),
                    rec.get("profile_version"),
                    int(bool(rec.get("posted_to_discord", False))),
                    now_iso,
                ),
            )

            draft = rec.get("draft")
            if draft is not None:
                conn.execute(
                    """
                    INSERT INTO drafts (
                        job_id, bullets_json, outreach_message, linkedin_search_query,
                        tailored_summary, grounding_retries, dropped_bullets, grounding_failed, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(job_id) DO UPDATE SET
                        bullets_json = excluded.bullets_json,
                        outreach_message = excluded.outreach_message,
                        linkedin_search_query = excluded.linkedin_search_query,
                        tailored_summary = excluded.tailored_summary,
                        grounding_retries = excluded.grounding_retries,
                        dropped_bullets = excluded.dropped_bullets,
                        grounding_failed = excluded.grounding_failed,
                        created_at = excluded.created_at
                    """,
                    (
                        job_id,
                        json.dumps(draft.get("bullets") or [], ensure_ascii=False),
                        str(draft.get("outreach_message") or ""),
                        str(draft.get("linkedin_search_query") or ""),
                        str(draft.get("tailored_summary") or ""),
                        int(draft.get("grounding_retries", 0)),
                        int(draft.get("dropped_bullets", 0)),
                        int(bool(draft.get("grounding_failed", False))),
                        now_iso,
                    ),
                )

            conn.execute(
                "UPDATE jobs SET processed_at = ? WHERE id = ?",
                (now_iso, job_id),
            )
        conn.commit()
    finally:
        conn.close()


def save_tailored_summary(
    db_path: str | None,
    job_id: int,
    tailored_summary: str,
    now: datetime | None = None,
) -> None:
    """Persist an on-demand tailored_summary without overwriting existing draft bullets/outreach."""
    clean = (tailored_summary or "").strip()
    if not clean:
        return
    now_iso = (now or datetime.now(timezone.utc)).isoformat()
    conn = connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO drafts (job_id, tailored_summary, created_at)
            VALUES (?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                tailored_summary = excluded.tailored_summary
            """,
            (int(job_id), clean, now_iso),
        )
        conn.commit()
    finally:
        conn.close()


def mark_posted_to_discord(db_path: str, job_ids: list[int]) -> None:
    """Mark evaluated jobs as delivered to Discord."""
    if not job_ids:
        return
    conn = connect(db_path)
    try:
        conn.executemany(
            "UPDATE evaluations SET posted_to_discord = 1 WHERE job_id = ?",
            [(int(jid),) for jid in job_ids],
        )
        conn.commit()
    finally:
        conn.close()


def _load_json_list(raw: str | None) -> list[Any]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
        return val if isinstance(val, list) else []
    except ValueError:
        return []


def set_application_status(
    db_path: str,
    job_id: int,
    status: str,
    now: datetime | None = None,
) -> None:
    """Upsert human triage status ('approved' / 'skipped') for a job."""
    now_iso = (now or datetime.now(timezone.utc)).isoformat()
    conn = connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO applications (job_id, status, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                status = excluded.status,
                updated_at = excluded.updated_at
            """,
            (int(job_id), status, now_iso),
        )
        conn.commit()
    finally:
        conn.close()


def get_job_full(db_path: str, job_id: int) -> dict[str, Any] | None:
    """Fetch joined job, snapshot, evaluation, and draft fields for a single job_id."""
    conn = connect(db_path)
    try:
        row = conn.execute(
            """
            SELECT j.id AS job_id, j.source, j.external_id, j.url, j.company, j.title,
                   j.location, j.is_remote, j.description, j.raw_salary_text, j.published_at,
                   j.created_at, j.eligible, j.prerank_score, j.shortlisted, j.rule_flags,
                   s.first_seen_at, COALESCE(s.repost_count, 0) AS repost_count,
                   e.evaluated_at, e.trust_score, e.trust_category, e.caution_trust, e.red_flags,
                   e.fit_score, COALESCE(e.auth_tag, j.auth_tag) AS auth_tag,
                   e.route, e.safe_comp_label, e.path_b_signals, e.missing_skills,
                   e.rationale, e.disclosed_salary_text, e.human_flag,
                   d.bullets_json, d.outreach_message, d.linkedin_search_query, d.tailored_summary,
                   a.status AS app_status, oc.status AS outreach_status, oc.sent_at AS outreach_sent_at
            FROM jobs j
            LEFT JOIN job_snapshots s ON j.id = s.job_id
            LEFT JOIN evaluations e ON j.id = e.job_id
            LEFT JOIN drafts d ON j.id = d.job_id
            LEFT JOIN applications a ON j.id = a.job_id
            LEFT JOIN outreach_contacts oc ON j.id = oc.job_id
            WHERE j.id = ?
            """,
            (int(job_id),),
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        return None
    rec = dict(row)
    rec["is_remote"] = bool(rec.get("is_remote"))
    rec["caution_trust"] = bool(rec.get("caution_trust"))
    rec["rule_flags"] = _load_json_list(rec.get("rule_flags"))
    rec["red_flags"] = _load_json_list(rec.get("red_flags"))
    rec["path_b_signals"] = _load_json_list(rec.get("path_b_signals"))
    rec["missing_skills"] = _load_json_list(rec.get("missing_skills"))
    bullets = _load_json_list(rec.pop("bullets_json", None))
    outreach_msg = rec.pop("outreach_message", None) or ""
    linkedin_q = rec.pop("linkedin_search_query", None) or ""
    tailored_summary = rec.pop("tailored_summary", None) or ""
    rec["draft"] = (
        {
            "bullets": bullets,
            "outreach_message": outreach_msg,
            "linkedin_search_query": linkedin_q,
            "tailored_summary": tailored_summary,
        }
        if (bullets or outreach_msg or linkedin_q or tailored_summary)
        else None
    )
    return rec


def flag_evaluation_human(
    db_path: str,
    job_id: int,
    flag: str = "fake",
) -> dict[str, Any] | None:
    """Set evaluations.human_flag for job_id and return the full joined job record."""
    conn = connect(db_path)
    try:
        conn.execute(
            "UPDATE evaluations SET human_flag = ? WHERE job_id = ?",
            (flag, int(job_id)),
        )
        conn.commit()
    finally:
        conn.close()
    return get_job_full(db_path, job_id)


def append_chat_turn(
    db_path: str,
    channel_id: str,
    role: str,
    content: str,
    now: datetime | None = None,
) -> None:
    """Persist a single chat turn for Discord /ask multi-turn memory."""
    now_iso = (now or datetime.now(timezone.utc)).isoformat()
    conn = connect(db_path)
    try:
        conn.execute(
            "INSERT INTO chat_turns (channel_id, role, content, created_at) VALUES (?, ?, ?, ?)",
            (channel_id or "default", role, content, now_iso),
        )
        conn.commit()
    finally:
        conn.close()


def get_recent_chat_turns(
    db_path: str,
    channel_id: str,
    limit: int = 6,
) -> list[dict[str, str]]:
    """Return the most recent chat turns for a channel in chronological order."""
    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT role, content FROM chat_turns
            WHERE channel_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (channel_id or "default", max(1, int(limit))),
        ).fetchall()
    finally:
        conn.close()
    return [{"role": str(r["role"]), "content": str(r["content"])} for r in reversed(rows)]


_UNAPPLIED_ELIGIBLE_SQL = (
    "j.eligible = 1 AND (e.route IS NULL OR e.route NOT IN ('auto_discard', 'Skip')) "
    "AND (a.status IS NULL OR a.status NOT IN ('approved', 'skipped')) "
    "AND oc.sent_at IS NULL AND (oc.status IS NULL OR oc.status NOT IN ('sent', 'replied', 'closed'))"
)


def query_jobs_for_chat(
    db_path: str,
    search: str = "",
    route: str = "",
    limit: int = 10,
    match_any: bool = False,
    recent_first: bool = False,
) -> list[dict[str, Any]]:
    """Query jobs + evaluations + application state for MCP search, /jobs, and /ask."""
    clauses: list[str] = []
    params: list[Any] = []

    clean_route = (route or "").strip()
    if clean_route == "unscored":
        clauses.append("j.eligible = 1 AND e.job_id IS NULL")
    elif clean_route == "shortlisted":
        clauses.append("j.shortlisted = 1 AND j.processed_at IS NULL")
    elif clean_route == "applied":
        clauses.append(
            "(a.status = 'approved' OR oc.sent_at IS NOT NULL OR oc.status IN ('sent', 'replied', 'closed'))"
        )
    elif clean_route == "unapplied":
        clauses.append(_UNAPPLIED_ELIGIBLE_SQL)
    elif clean_route == "eligible":
        clauses.append(
            "j.eligible = 1 AND (e.route IS NULL OR e.route NOT IN ('auto_discard', 'Skip')) "
            "AND (a.status IS NULL OR a.status != 'skipped')"
        )
    elif clean_route:
        clauses.append("e.route = ?")
        params.append(clean_route)
    elif recent_first or search.strip():
        clauses.append("(e.route IS NULL OR e.route != 'auto_discard')")
    else:
        clauses.append("((e.job_id IS NOT NULL AND e.route != 'auto_discard') OR j.shortlisted = 1)")

    tokens = [t.lower() for t in search.strip().split() if t.strip()][:4]
    if tokens:
        tok_clauses: list[str] = []
        for tok in tokens:
            like = f"%{tok}%"
            tok_clauses.append(
                "(LOWER(j.title) LIKE ? OR LOWER(j.company) LIKE ? OR LOWER(j.location) LIKE ? OR LOWER(j.description) LIKE ?)"
            )
            params.extend([like, like, like, like])
        joiner = " OR " if match_any else " AND "
        clauses.append(f"({joiner.join(tok_clauses)})")

    where_sql = " AND ".join(clauses)
    if clean_route == "applied":
        order_sql = "COALESCE(oc.sent_at, a.updated_at, j.created_at) DESC, j.id DESC"
    elif recent_first:
        order_sql = "j.created_at DESC, j.id DESC"
    else:
        order_sql = "COALESCE(e.fit_score, 0) DESC, COALESCE(j.prerank_score, 0) DESC, j.id DESC"
    conn = connect(db_path)
    try:
        rows = conn.execute(
            f"""
            SELECT j.id AS job_id, j.company, j.title, j.location, j.is_remote, j.url,
                   j.created_at, j.published_at, j.prerank_score, s.first_seen_at, e.evaluated_at,
                   e.route, e.fit_score, e.trust_score, COALESCE(e.auth_tag, j.auth_tag) AS auth_tag,
                   e.safe_comp_label, e.missing_skills,
                   a.status AS app_status, a.updated_at AS app_updated_at,
                   oc.status AS outreach_status, oc.sent_at AS outreach_sent_at,
                   COALESCE(s.repost_count, 0) AS repost_count
            FROM jobs j
            LEFT JOIN evaluations e ON j.id = e.job_id
            LEFT JOIN job_snapshots s ON j.id = s.job_id
            LEFT JOIN applications a ON j.id = a.job_id
            LEFT JOIN outreach_contacts oc ON j.id = oc.job_id
            WHERE {where_sql}
            ORDER BY {order_sql}
            LIMIT ?
            """,
            (*params, max(1, int(limit))),
        ).fetchall()
    finally:
        conn.close()

    results: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["is_remote"] = bool(item.get("is_remote"))
        item["missing_skills"] = _load_json_list(item.get("missing_skills"))
        results.append(item)
    return results


def get_db_overview_stats(
    db_path: str,
    now: datetime | None = None,
    local_locations: Sequence[str] = (),
) -> dict[str, Any]:
    """Return aggregate job, route, application, and missing-skill counts from SQLite."""
    from collections import Counter

    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    today_start = ref_now.replace(hour=0, minute=0, second=0, microsecond=0)
    cutoff_24h = ref_now - timedelta(hours=24)
    cutoff_7d = ref_now - timedelta(days=7)

    conn = connect(db_path)
    try:
        total_jobs = int(conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0])
        eligible_jobs = int(conn.execute("SELECT COUNT(*) FROM jobs WHERE eligible = 1").fetchone()[0])
        shortlisted_jobs = int(conn.execute("SELECT COUNT(*) FROM jobs WHERE shortlisted = 1").fetchone()[0])
        evaluated_jobs = int(conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0])
        route_rows = conn.execute("SELECT route, COUNT(*) AS cnt FROM evaluations GROUP BY route").fetchall()
        app_rows = conn.execute("SELECT status, COUNT(*) AS cnt FROM applications GROUP BY status").fetchall()
        outreach_sent = int(
            conn.execute("SELECT COUNT(*) FROM outreach_contacts WHERE sent_at IS NOT NULL").fetchone()[0]
        )
        replies = int(
            conn.execute("SELECT COUNT(*) FROM outreach_contacts WHERE status = 'replied'").fetchone()[0]
        )
        flagged_fake = int(
            conn.execute("SELECT COUNT(*) FROM evaluations WHERE human_flag = 'fake'").fetchone()[0]
        )
        skill_rows = conn.execute(
            "SELECT missing_skills FROM evaluations WHERE route NOT IN ('auto_discard', 'Skip')"
        ).fetchall()
        job_rows = conn.execute("SELECT location, title, eligible, created_at FROM jobs").fetchall()
        eval_ts_rows = conn.execute("SELECT evaluated_at FROM evaluations").fetchall()
        last_seen_row = conn.execute("SELECT MAX(last_seen_at) FROM job_snapshots").fetchone()
        last_created_row = conn.execute("SELECT MAX(created_at) FROM jobs").fetchone()
        local_jobs = sum(
            1
            for r in job_rows
            if is_local_location(r["location"] or "", r["title"] or "", local_locations)
        )
        local_eligible = sum(
            1
            for r in job_rows
            if r["eligible"] == 1
            and is_local_location(r["location"] or "", r["title"] or "", local_locations)
        )
        unapplied_eligible = int(
            conn.execute(
                f"""
                SELECT COUNT(*)
                FROM jobs j
                LEFT JOIN evaluations e ON j.id = e.job_id
                LEFT JOIN applications a ON j.id = a.job_id
                LEFT JOIN outreach_contacts oc ON j.id = oc.job_id
                WHERE {_UNAPPLIED_ELIGIBLE_SQL}
                """
            ).fetchone()[0]
        )
        loc_rows = conn.execute(
            "SELECT location, COUNT(*) AS cnt FROM jobs WHERE TRIM(location) != '' "
            "GROUP BY location ORDER BY cnt DESC LIMIT 10"
        ).fetchall()
    finally:
        conn.close()

    new_jobs_today = 0
    new_jobs_24h = 0
    new_jobs_7d = 0
    for r in job_rows:
        dt = _parse_iso_utc(r["created_at"])
        if dt is None:
            continue
        if dt >= today_start:
            new_jobs_today += 1
        if dt >= cutoff_24h:
            new_jobs_24h += 1
        if dt >= cutoff_7d:
            new_jobs_7d += 1

    evaluated_today = sum(
        1
        for r in eval_ts_rows
        if (dt := _parse_iso_utc(r["evaluated_at"])) is not None and dt >= today_start
    )
    last_sourcing_at = (
        (last_seen_row[0] if last_seen_row and last_seen_row[0] else None)
        or (last_created_row[0] if last_created_row and last_created_row[0] else None)
    )

    by_route = {str(r["route"]): int(r["cnt"]) for r in route_rows}
    by_app = {str(r["status"]): int(r["cnt"]) for r in app_rows}
    counts: Counter[str] = Counter()
    labels: dict[str, Counter[str]] = {}
    for r in skill_rows:
        for raw in _load_json_list(r["missing_skills"]):
            s = str(raw).strip()
            if s:
                k = s.lower()
                counts[k] += 1
                labels.setdefault(k, Counter())[s] += 1
    top_missing = [
        {"skill": labels[k].most_common(1)[0][0], "count": cnt}
        for k, cnt in counts.most_common(6)
    ]

    return {
        "total_jobs": total_jobs,
        "eligible_jobs": eligible_jobs,
        "shortlisted_jobs": shortlisted_jobs,
        "evaluated_jobs": evaluated_jobs,
        "new_jobs_today": new_jobs_today,
        "new_jobs_24h": new_jobs_24h,
        "new_jobs_7d": new_jobs_7d,
        "evaluated_today": evaluated_today,
        "last_sourcing_at": last_sourcing_at,
        "as_of_utc": ref_now.isoformat(),
        "by_route": by_route,
        "approved": by_app.get("approved", 0),
        "skipped": by_app.get("skipped", 0),
        "outreach_sent": outreach_sent,
        "replies": replies,
        "flagged_fake": flagged_fake,
        "top_missing_skills": top_missing,
        "local_jobs": local_jobs,
        "local_eligible": local_eligible,
        "unapplied_eligible": unapplied_eligible,
        "top_locations": [
            {"location": str(r["location"]), "count": int(r["cnt"])} for r in loc_rows
        ],
    }


_SKILL_MASTERY_COLUMNS = frozenset(
    {
        "skill_name",
        "status",
        "repo_url",
        "target_path",
        "commit_sha",
        "gate1_passed",
        "gate1_summary",
        "code_snippet",
        "defense_questions_json",
        "defense_score",
        "defense_feedback",
        "retention_due_at",
        "retention_question",
        "retention_score",
        "promoted_at",
    }
)


def normalize_skill_key(skill_name: str) -> str:
    """Return canonical lowercase key for matching skills in skill_mastery."""
    return re.sub(r"\s+", " ", (skill_name or "").strip().lower())


def _row_to_skill_mastery(row: sqlite3.Row | None) -> dict[str, Any] | None:
    if row is None:
        return None
    d = dict(row)
    d["gate1_passed"] = bool(d.get("gate1_passed"))
    d["defense_questions"] = _load_json_list(d.get("defense_questions_json"))
    return d


def upsert_skill_mastery(
    db_path: str | None,
    skill_name: str,
    fields: Mapping[str, Any],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Insert or update a skill_mastery row using whitelisted columns and return the saved record."""
    clean_name = " ".join((skill_name or "").split()).strip()
    key = normalize_skill_key(clean_name)
    if not key:
        raise ValueError("skill_name must not be empty.")
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    now_iso = ref_now.isoformat()

    updates: dict[str, Any] = {}
    for k, v in fields.items():
        if k not in _SKILL_MASTERY_COLUMNS:
            raise ValueError(f"Unsupported skill_mastery column: {k}")
        updates[k] = int(bool(v)) if k == "gate1_passed" else v

    conn = connect(db_path)
    try:
        existing = conn.execute(
            "SELECT id FROM skill_mastery WHERE skill_key = ?", (key,)
        ).fetchone()
        if existing is None:
            cols = ["skill_key", "skill_name", "updated_at", *updates.keys()]
            vals = [key, clean_name, now_iso, *updates.values()]
            placeholders = ", ".join("?" for _ in cols)
            conn.execute(
                f"INSERT INTO skill_mastery ({', '.join(cols)}) VALUES ({placeholders})",
                vals,
            )
        else:
            assignments = [f"{col} = ?" for col in updates]
            assignments.append("updated_at = ?")
            vals = [*updates.values(), now_iso, existing["id"]]
            conn.execute(
                f"UPDATE skill_mastery SET {', '.join(assignments)} WHERE id = ?",
                vals,
            )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM skill_mastery WHERE skill_key = ?", (key,)
        ).fetchone()
        return _row_to_skill_mastery(row) or {}
    finally:
        conn.close()


def get_skill_mastery(
    db_path: str | None = None,
    *,
    skill_name: str | None = None,
    row_id: int | None = None,
) -> dict[str, Any] | None:
    """Fetch a single skill_mastery row by normalized skill_name or integer row_id."""
    conn = connect(db_path)
    try:
        if row_id is not None:
            row = conn.execute(
                "SELECT * FROM skill_mastery WHERE id = ?", (int(row_id),)
            ).fetchone()
        elif skill_name is not None:
            key = normalize_skill_key(skill_name)
            if not key:
                return None
            row = conn.execute(
                "SELECT * FROM skill_mastery WHERE skill_key = ?", (key,)
            ).fetchone()
        else:
            return None
        return _row_to_skill_mastery(row)
    finally:
        conn.close()


def list_skill_mastery(db_path: str | None = None) -> list[dict[str, Any]]:
    """Return all tracked skill_mastery records ordered by most recently updated."""
    conn = connect(db_path)
    try:
        rows = conn.execute(
            "SELECT * FROM skill_mastery ORDER BY updated_at DESC, id ASC"
        ).fetchall()
        return [r for row in rows if (r := _row_to_skill_mastery(row)) is not None]
    finally:
        conn.close()
