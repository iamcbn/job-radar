from __future__ import annotations

import inspect
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping

from fastapi import FastAPI, HTTPException, Request
from nacl.exceptions import BadSignatureError
from nacl.signing import VerifyKey

if TYPE_CHECKING:
    import httpx

ALLOWED_ACTIONS = frozenset(
    {
        "approve",
        "pathb_keep",
        "pathc_keep",
        "skip",
        "flag_fake",
        "outreach_sent",
        "outreach_replied",
        "growth_promote",
        "growth_keep",
    }
)
ALLOWED_COMMANDS = frozenset({"ask", "jobs", "stats", "profile", "growth"})


def verify_discord_signature(
    public_key_hex: str,
    signature_hex: str,
    timestamp: str,
    raw_body: bytes,
) -> bool:
    """Verify Discord Ed25519 signature over timestamp + raw body bytes."""
    if not public_key_hex or not signature_hex or not timestamp:
        return False
    try:
        verify_key = VerifyKey(bytes.fromhex(public_key_hex.strip()))
        verify_key.verify(timestamp.encode("utf-8") + raw_body, bytes.fromhex(signature_hex.strip()))
        return True
    except (BadSignatureError, ValueError, TypeError):
        return False


def build_outreach_embed(job_record: dict[str, Any]) -> dict[str, Any]:
    """Format full #outreach card with grounded CV bullets, cover notes, HM search, and outreach draft."""
    from services.job_agent.agents.tailor_agent import _clean_claim_id_leaks
    from services.job_agent.discord_bot.digest import (
        COLOR_PATH_A,
        MAX_EMBED_CHARS,
        MAX_FIELD_CHARS,
        _embed_char_count,
        _truncate,
    )

    job_id = job_record.get("job_id")
    title = str(job_record.get("title") or "")
    company = str(job_record.get("company") or "")
    url = str(job_record.get("url") or "").strip()
    draft = job_record.get("draft") or {}

    bullets = draft.get("bullets") or []
    bullet_lines = [
        f"• {_clean_claim_id_leaks(str(b.get('text', b) if isinstance(b, dict) else b))}" for b in bullets
    ]
    bullets_val = "\n".join(bullet_lines) if bullet_lines else "No tailored bullets saved for this job."

    safe_comp = str(job_record.get("safe_comp_label") or "Comp undisclosed")
    rationale = str(job_record.get("rationale") or "").strip()
    cover_parts = [p for p in (safe_comp, rationale, f"[Apply here]({url})" if url else "") if p]

    linkedin_q = str(draft.get("linkedin_search_query") or "").strip()
    if not linkedin_q:
        clean_co = company.strip() or "Company"
        linkedin_q = f'"Engineering Manager" OR "Head of Data" "{clean_co}"'

    outreach_msg = _clean_claim_id_leaks(str(draft.get("outreach_message") or "")) or (
        "No outreach draft saved — use the grounded bullets above to craft a 3-line note."
    )

    fields = [
        {"name": "Grounded CV Bullets", "value": _truncate(bullets_val, MAX_FIELD_CHARS), "inline": False},
        {"name": "Cover Notes & Fit", "value": _truncate("\n".join(cover_parts), MAX_FIELD_CHARS), "inline": False},
        {"name": "Hiring-Manager Search", "value": _truncate(f"`{linkedin_q}`", MAX_FIELD_CHARS), "inline": False},
        {"name": "Outreach Draft", "value": _truncate(outreach_msg, MAX_FIELD_CHARS), "inline": False},
    ]

    embed: dict[str, Any] = {
        "title": _truncate(f"[Outreach Pack] {title} — {company}", 256),
        "color": COLOR_PATH_A,
        "fields": fields,
        "footer": {"text": f"Job ID #{job_id} | {job_record.get('source', 'ats')}"},
    }
    if url:
        embed["url"] = url

    while _embed_char_count(embed) > MAX_EMBED_CHARS and embed["fields"]:
        embed["fields"].pop()
    return embed


def append_feedback_eval(
    job_record: dict[str, Any],
    feedback_path: str | Path = "./data/feedback_evals.jsonl",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Append a human-flagged fake job to feedback_evals.jsonl for Stage 3 eval expansion."""
    job_id = int(job_record["job_id"])
    now_iso = (now or datetime.now(timezone.utc)).isoformat()
    row = {
        "sample_id": f"feedback_{job_id}",
        "job_id": job_id,
        "source": job_record.get("source") or "",
        "external_id": job_record.get("external_id") or "",
        "url": job_record.get("url") or "",
        "company": job_record.get("company") or "",
        "title": job_record.get("title") or "",
        "location": job_record.get("location") or "",
        "is_remote": bool(job_record.get("is_remote")),
        "description": job_record.get("description") or "",
        "raw_salary_text": job_record.get("raw_salary_text"),
        "published_at": job_record.get("published_at"),
        "repost_count": int(job_record.get("repost_count") or 0),
        "trust_score": job_record.get("trust_score"),
        "trust_category": job_record.get("trust_category"),
        "label_trust": "scam",
        "human_flag": "fake",
        "flagged_at": now_iso,
    }
    target = Path(feedback_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


async def _patch_interaction_original(
    client: httpx.AsyncClient,
    app_id: str,
    interaction_token: str,
    content: str,
) -> None:
    if not app_id or not interaction_token:
        return
    from services.job_agent.discord_bot.digest import _post_discord_with_retry

    url = f"https://discord.com/api/v10/webhooks/{app_id}/{interaction_token}/messages/@original"
    await _post_discord_with_retry(
        client, url, {}, {"content": content[:2000]}, method="PATCH"
    )


async def execute_button_action(
    action: str,
    job_id: int,
    interaction_token: str,
    *,
    db_path: str = "./data/job_agent.db",
    feedback_path: str | Path = "./data/feedback_evals.jsonl",
    profile_path: str | Path = "./config/profile.json",
    env: Mapping[str, str] | None = None,
    discord_client: httpx.AsyncClient | None = None,
    llm_client: Any = None,
    on_saved: Callable[[], Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Process a deferred Discord button click, persist state, post #outreach, and PATCH @original."""
    import httpx

    from services.job_agent.agents.outreach_crm import (
        mark_outreach_replied,
        mark_outreach_sent,
        upsert_outreach_draft,
    )
    from services.job_agent.agents.tailor_agent import (
        fallback_grounded_bullets,
        fallback_outreach_message,
        generate_cover_letter_with_grounding,
        generate_tailored_summary_with_grounding,
        validate_cached_summary,
    )
    from services.job_agent.cv_pdf import (
        build_cover_letter_filename,
        build_tailored_cv_filename,
        generate_cover_letter_pdf,
        generate_tailored_cv_pdf,
    )
    from services.job_agent.db import (
        flag_evaluation_human,
        get_job_full,
        init_db,
        save_tailored_summary,
        set_application_status,
    )
    from services.job_agent.discord_bot.digest import (
        build_outreach_components,
        send_discord_embeds,
    )

    init_db(db_path)
    src_env = env if env is not None else os.environ
    app_id = (src_env.get("DISCORD_APPLICATION_ID") or src_env.get("DISCORD_APP_ID") or "").strip()
    bot_token = (src_env.get("DISCORD_BOT_TOKEN") or "").strip()
    outreach_channel_id = (src_env.get("DISCORD_OUTREACH_CHANNEL_ID") or "").strip()

    async def _commit_callback() -> None:
        if on_saved is not None:
            res = on_saved()
            if inspect.isawaitable(res):
                await res

    owns_client = discord_client is None
    http = discord_client or httpx.AsyncClient()
    try:
        if action in ("approve", "pathb_keep", "pathc_keep"):
            rec = get_job_full(db_path, job_id)
            if rec is None:
                status_msg = f"⚠️ Job #{job_id} not found in SQLite."
                await _patch_interaction_original(http, app_id, interaction_token, status_msg)
                return {"ok": False, "action": action, "job_id": job_id, "error": "job_not_found"}

            set_application_status(db_path, job_id, "approved", now=now)
            upsert_outreach_draft(db_path, job_id, str(rec["company"]), str(rec["title"]), now=now)

            attachments: list[tuple[str, bytes, str]] = []
            prof_file = Path(profile_path)
            if prof_file.is_file():
                profile = json.loads(prof_file.read_text(encoding="utf-8"))
                draft = dict(rec.get("draft") or {})
                if not draft.get("bullets"):
                    draft["bullets"] = [
                        b.model_dump() for b in fallback_grounded_bullets(rec, profile, limit=4)
                    ]
                if not str(draft.get("outreach_message") or "").strip():
                    draft["outreach_message"] = fallback_outreach_message(
                        rec, profile, draft.get("bullets")
                    )
                if not validate_cached_summary(str(draft.get("tailored_summary") or ""), rec, profile):
                    draft["tailored_summary"] = await generate_tailored_summary_with_grounding(
                        rec,
                        profile,
                        llm_client=llm_client,
                        env=src_env,
                    )
                    save_tailored_summary(db_path, job_id, draft["tailored_summary"], now=now)
                rec["draft"] = draft
                cand_name = str(profile.get("name") or src_env.get("CANDIDATE_NAME") or "")
                pdf_bytes = generate_tailored_cv_pdf(rec, profile, env=src_env)
                filename = build_tailored_cv_filename(
                    str(rec.get("company") or ""),
                    str(rec.get("title") or ""),
                    job_id,
                    candidate_name=cand_name,
                )
                attachments.append((filename, pdf_bytes, "application/pdf"))

                cover_letter = await generate_cover_letter_with_grounding(
                    rec,
                    profile,
                    llm_client=llm_client,
                    env=src_env,
                )
                cl_bytes = generate_cover_letter_pdf(
                    rec,
                    profile,
                    cover_letter,
                    env=src_env,
                    now=now,
                )
                cl_filename = build_cover_letter_filename(
                    str(rec.get("company") or ""),
                    str(rec.get("title") or ""),
                    job_id,
                    candidate_name=cand_name,
                )
                attachments.append((cl_filename, cl_bytes, "application/pdf"))

            await _commit_callback()

            if bot_token and outreach_channel_id:
                await send_discord_embeds(
                    bot_token=bot_token,
                    channel_id=outreach_channel_id,
                    embeds=[build_outreach_embed(rec)],
                    components_list=[build_outreach_components(job_id)],
                    attachments=attachments or None,
                    delay_seconds=0.0,
                    client=http,
                )
            status_msg = (
                f"✅ Approved (Job #{job_id}) — outreach pack + tailored CV & cover letter PDFs posted to #outreach."
                if attachments
                else f"✅ Approved (Job #{job_id}) — full outreach pack posted to #outreach."
            )
            await _patch_interaction_original(http, app_id, interaction_token, status_msg)
            return {"ok": True, "action": action, "job_id": job_id, "status": "approved"}

        if action == "skip":
            set_application_status(db_path, job_id, "skipped", now=now)
            await _commit_callback()
            status_msg = f"⏭️ Skipped (Job #{job_id})."
            await _patch_interaction_original(http, app_id, interaction_token, status_msg)
            return {"ok": True, "action": action, "job_id": job_id, "status": "skipped"}

        if action == "flag_fake":
            rec = flag_evaluation_human(db_path, job_id, "fake")
            set_application_status(db_path, job_id, "skipped", now=now)
            logged = False
            if rec is not None:
                append_feedback_eval(rec, feedback_path=feedback_path, now=now)
                logged = True
            await _commit_callback()
            status_msg = f"🚩 Flagged fake (Job #{job_id}) and logged to feedback_evals.jsonl."
            await _patch_interaction_original(http, app_id, interaction_token, status_msg)
            return {"ok": True, "action": action, "job_id": job_id, "logged_eval": logged}

        if action == "outreach_sent":
            updated = mark_outreach_sent(db_path, job_id, now=now)
            await _commit_callback()
            status_msg = (
                f"📤 Outreach marked sent (Job #{job_id}). Day 5 & Day 12 reminders armed."
                if updated
                else f"ℹ️ Job #{job_id} already replied/closed or missing."
            )
            await _patch_interaction_original(http, app_id, interaction_token, status_msg)
            return {"ok": updated, "action": action, "job_id": job_id}

        if action == "outreach_replied":
            updated = mark_outreach_replied(db_path, job_id, now=now)
            await _commit_callback()
            status_msg = (
                f"🎉 Reply logged (Job #{job_id}) — all follow-up reminders stopped."
                if updated
                else f"⚠️ Job #{job_id} not found in SQLite."
            )
            await _patch_interaction_original(http, app_id, interaction_token, status_msg)
            return {"ok": updated, "action": action, "job_id": job_id}

        if action == "growth_promote":
            from services.job_agent.agents.growth_agent import promote_mastered_skill

            res = promote_mastered_skill(db_path, profile_path, row_id=job_id, now=now)
            if res.get("ok"):
                await _commit_callback()
                msg = f"✅ Promoted **{res['skill']}** to `profile.json` (`v{res['profile_version']}`) with grounded claim `{res['claim_id']}`."
            else:
                msg = f"ℹ️ {res.get('error') or 'Could not promote skill.'}"
            await _patch_interaction_original(http, app_id, interaction_token, msg)
            return {**res, "action": action, "skill_row_id": job_id}

        if action == "growth_keep":
            from services.job_agent.db import get_skill_mastery

            row = get_skill_mastery(db_path, row_id=job_id)
            sname = row["skill_name"] if row else f"skill #{job_id}"
            await _patch_interaction_original(
                http,
                app_id,
                interaction_token,
                f"📚 Kept **{sname}** in practice queue (promote anytime with `/growth action:promote skill:{sname}`).",
            )
            return {"ok": True, "action": action, "skill_row_id": job_id, "skill": sname}

        raise ValueError(f"Unsupported action: {action}")
    finally:
        if owns_client:
            await http.aclose()


def create_webhook_app(
    *,
    public_key: str | None = None,
    spawn_action: Callable[[str, int, str], Any] | None = None,
    spawn_command: Callable[[str, dict[str, Any], str, str], Any] | None = None,
) -> FastAPI:
    """Create FastAPI app handling Discord Ed25519 verification, PING, slash commands, and buttons."""
    app = FastAPI(title="job-radar-discord-webhook")

    async def handle_interaction(request: Request) -> dict[str, int]:
        raw_body = await request.body()
        resolved_key = (
            public_key if public_key is not None else os.environ.get("DISCORD_PUBLIC_KEY", "")
        )
        sig = request.headers.get("X-Signature-Ed25519", "")
        ts = request.headers.get("X-Signature-Timestamp", "")
        if not verify_discord_signature(resolved_key, sig, ts, raw_body):
            print(
                f"Discord sig rejected: has_key={bool(resolved_key)} "
                f"key_len={len(resolved_key.strip())} has_sig={bool(sig)} has_ts={bool(ts)}"
            )
            raise HTTPException(status_code=401, detail="Invalid request signature")

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON payload") from exc

        interaction_type = payload.get("type")
        if interaction_type == 1:
            return {"type": 1}

        if interaction_type == 2:
            data = payload.get("data") or {}
            cmd_name = str(data.get("name") or "").strip().lower()
            if cmd_name not in ALLOWED_COMMANDS:
                raise HTTPException(status_code=400, detail="Unsupported slash command")
            resolved_attachments = (data.get("resolved") or {}).get("attachments") or {}
            options: dict[str, Any] = {}
            for opt in data.get("options") or []:
                if not isinstance(opt, dict) or not opt.get("name"):
                    continue
                name = str(opt["name"])
                val = opt.get("value")
                options[name] = val
                if opt.get("type") == 11 and str(val) in resolved_attachments:
                    options[f"{name}_attachment"] = resolved_attachments[str(val)]
            channel_id = str(payload.get("channel_id") or "")
            token = str(payload.get("token") or "")
            if spawn_command is not None:
                res = spawn_command(cmd_name, options, channel_id, token)
                if inspect.isawaitable(res):
                    await res
            return {"type": 5}

        if interaction_type == 3:
            custom_id = str((payload.get("data") or {}).get("custom_id") or "")
            action, sep, raw_job_id = custom_id.partition(":")
            if not sep or action not in ALLOWED_ACTIONS:
                raise HTTPException(status_code=400, detail="Invalid interaction custom_id")
            try:
                job_id = int(raw_job_id)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail="Invalid job_id in custom_id") from exc

            token = str(payload.get("token") or "")
            if spawn_action is not None:
                res = spawn_action(action, job_id, token)
                if inspect.isawaitable(res):
                    await res
            return {"type": 6}

        raise HTTPException(status_code=400, detail="Unsupported interaction type")

    app.add_api_route("/", handle_interaction, methods=["POST"])
    app.add_api_route("/interactions", handle_interaction, methods=["POST"])
    return app
