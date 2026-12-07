from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Mapping

import httpx

from services.job_agent.db import _parse_iso_utc, connect, init_db
from services.job_agent.discord_bot.digest import send_discord_text


def _ensure_contact_row(conn: Any, job_id: int, now_iso: str) -> tuple[str, str] | None:
    row = conn.execute(
        "SELECT company, target_role, status FROM outreach_contacts WHERE job_id = ?",
        (int(job_id),),
    ).fetchone()
    if row is not None:
        return str(row["company"]), str(row["status"])
    job = conn.execute(
        "SELECT company, title FROM jobs WHERE id = ?",
        (int(job_id),),
    ).fetchone()
    if job is None:
        return None
    conn.execute(
        """
        INSERT INTO outreach_contacts (job_id, company, target_role, status, updated_at)
        VALUES (?, ?, ?, 'drafted', ?)
        """,
        (int(job_id), str(job["company"]), str(job["title"]), now_iso),
    )
    return str(job["company"]), "drafted"


def upsert_outreach_draft(
    db_path: str,
    job_id: int,
    company: str,
    target_role: str,
    now: datetime | None = None,
) -> None:
    """Create privacy-minimal outreach contact row (no recruiter PII) without overwriting active status."""
    now_iso = (now or datetime.now(timezone.utc)).isoformat()
    conn = connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO outreach_contacts (job_id, company, target_role, status, updated_at)
            VALUES (?, ?, ?, 'drafted', ?)
            ON CONFLICT(job_id) DO UPDATE SET
                company = excluded.company,
                target_role = excluded.target_role,
                updated_at = excluded.updated_at
            """,
            (int(job_id), company, target_role, now_iso),
        )
        conn.commit()
    finally:
        conn.close()


def mark_outreach_sent(
    db_path: str,
    job_id: int,
    now: datetime | None = None,
) -> bool:
    """Mark manual outreach sent (sets sent_at = now) unless already replied or closed."""
    now_iso = (now or datetime.now(timezone.utc)).isoformat()
    conn = connect(db_path)
    try:
        ensured = _ensure_contact_row(conn, job_id, now_iso)
        if ensured is None:
            return False
        _, current_status = ensured
        if current_status in ("replied", "closed"):
            conn.commit()
            return False
        conn.execute(
            """
            UPDATE outreach_contacts
            SET status = 'sent', sent_at = COALESCE(sent_at, ?), updated_at = ?
            WHERE job_id = ?
            """,
            (now_iso, now_iso, int(job_id)),
        )
        conn.commit()
        return True
    finally:
        conn.close()


def mark_outreach_replied(
    db_path: str,
    job_id: int,
    now: datetime | None = None,
) -> bool:
    """Mark outreach replied, stopping all Day 5 / Day 12 reminders."""
    now_iso = (now or datetime.now(timezone.utc)).isoformat()
    conn = connect(db_path)
    try:
        ensured = _ensure_contact_row(conn, job_id, now_iso)
        if ensured is None:
            return False
        conn.execute(
            "UPDATE outreach_contacts SET status = 'replied', updated_at = ? WHERE job_id = ?",
            (now_iso, int(job_id)),
        )
        conn.commit()
        return True
    finally:
        conn.close()


def get_due_outreach_reminders(
    db_path: str,
    *,
    now: datetime | None = None,
    mark_reminded: bool = False,
) -> dict[str, Any]:
    """Inspect (and optionally mark) Day 5 and Day 12 follow-up reminders due for active outreach."""
    init_db(db_path)
    ref_now = now or datetime.now(timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=timezone.utc)
    now_iso = ref_now.isoformat()

    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT job_id, company, target_role, sent_at, day5_reminded, day12_reminded
            FROM outreach_contacts
            WHERE status = 'sent' AND sent_at IS NOT NULL
            ORDER BY job_id ASC
            """
        ).fetchall()
        contacts = [dict(r) for r in rows]
    finally:
        conn.close()

    day5_due: list[dict[str, Any]] = []
    day12_due: list[dict[str, Any]] = []
    notifications: list[str] = []

    for c in contacts:
        sent_dt = _parse_iso_utc(c.get("sent_at"))
        if sent_dt is None:
            continue
        elapsed_days = (ref_now - sent_dt).total_seconds() / 86400.0
        jid = int(c["job_id"])
        company = c["company"]
        role = c["target_role"]

        if elapsed_days >= 12.0 and not c["day12_reminded"]:
            msg = (
                f"📌 **Day 12 Final Check-in (Job #{jid})** — {role} @ **{company}**\n"
                "No reply yet after 12 days. Send one short polite closing note if you'd like, "
                "or move on—this outreach thread is now marked **closed** (no further reminders)."
            )
            notifications.append(msg)
            day12_due.append({"job_id": jid, "company": company, "role": role, "days_elapsed": round(elapsed_days, 1), "message": msg})
        elif elapsed_days >= 5.0 and not c["day5_reminded"]:
            msg = (
                f"⏰ **Day 5 Follow-up Reminder (Job #{jid})** — {role} @ **{company}**\n"
                "5 days since your outreach note. Consider a brief, polite 2-line bump on LinkedIn/email."
            )
            notifications.append(msg)
            day5_due.append({"job_id": jid, "company": company, "role": role, "days_elapsed": round(elapsed_days, 1), "message": msg})

    if mark_reminded and (day5_due or day12_due):
        conn = connect(db_path)
        try:
            for item in day5_due:
                conn.execute(
                    "UPDATE outreach_contacts SET day5_reminded = 1, updated_at = ? WHERE job_id = ?",
                    (now_iso, item["job_id"]),
                )
            for item in day12_due:
                conn.execute(
                    """
                    UPDATE outreach_contacts
                    SET day12_reminded = 1, status = 'closed', updated_at = ?
                    WHERE job_id = ?
                    """,
                    (now_iso, item["job_id"]),
                )
            conn.commit()
        finally:
            conn.close()

    return {
        "checked": len(contacts),
        "day5_due": day5_due,
        "day12_due": day12_due,
        "notifications": notifications,
        "marked_reminded": mark_reminded,
    }


async def run_outreach_reminders(
    db_path: str = "./data/job_agent.db",
    *,
    now: datetime | None = None,
    env: Mapping[str, str] | None = None,
    discord_client: httpx.AsyncClient | None = None,
    post_to_discord: bool = True,
) -> dict[str, int]:
    """Post polite Day 5 and Day 12 follow-up nudges for active sent outreach, then close at Day 12."""
    src_env = env if env is not None else os.environ
    due = get_due_outreach_reminders(db_path, now=now, mark_reminded=False)
    notifications: list[str] = due["notifications"]

    if post_to_discord and notifications:
        bot_token = src_env["DISCORD_BOT_TOKEN"]
        channel_id = src_env["DISCORD_OUTREACH_CHANNEL_ID"]
        for msg in notifications:
            await send_discord_text(
                bot_token=bot_token,
                channel_id=channel_id,
                content=msg,
                client=discord_client,
            )

    if due["day5_due"] or due["day12_due"]:
        get_due_outreach_reminders(db_path, now=now, mark_reminded=True)

    return {
        "checked": due["checked"],
        "day5_sent": len(due["day5_due"]),
        "day12_closed": len(due["day12_due"]),
    }
