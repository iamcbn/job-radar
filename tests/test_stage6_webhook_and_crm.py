from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient
from nacl.signing import SigningKey
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.job_agent.agents.comp_router import ROUTE_PATH_A, ROUTE_PATH_B, ROUTE_STRETCH
from services.job_agent.agents.growth_agent import run_weekly_growth_review
from services.job_agent.agents.outreach_crm import (
    mark_outreach_replied,
    mark_outreach_sent,
    run_outreach_reminders,
    upsert_outreach_draft,
)
from services.job_agent.cv_pdf import generate_tailored_cv_pdf
from services.job_agent.db import init_db, save_evaluations_and_drafts, set_application_status, upsert_jobs
from services.job_agent.discord_bot.chat_assistant import execute_slash_command
from services.job_agent.discord_bot.digest import build_digest_components, send_discord_embeds
from services.job_agent.discord_bot.webhook import create_webhook_app, execute_button_action
from services.job_agent.schemas import NormalizedJob, WeeklyGrowthSprint
from services.private_llm.client import PrivateLLMClient


def _sign(signing_key: SigningKey, timestamp: str, body: bytes) -> dict[str, str]:
    sig = signing_key.sign(timestamp.encode("utf-8") + body).signature.hex()
    return {"X-Signature-Ed25519": sig, "X-Signature-Timestamp": timestamp}


def _seed_job_with_eval(db_path: str, external_id: str = "j1", company: str = "SensorCo") -> int:
    init_db(db_path)
    now = datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc)
    upsert_jobs(
        [
            NormalizedJob(
                source="greenhouse",
                external_id=external_id,
                url=f"https://example.com/{external_id}",
                company=company,
                title="Telemetry Data Scientist",
                location="Remote - Worldwide",
                is_remote=True,
                description="Build telemetry anomaly detection pipelines.",
                raw_salary_text="$120,000/yr",
            )
        ],
        db_path=db_path,
        now=now,
    )
    with sqlite3.connect(db_path) as conn:
        job_id = int(conn.execute("SELECT id FROM jobs WHERE external_id = ?", (external_id,)).fetchone()[0])

    save_evaluations_and_drafts(
        db_path,
        [
            {
                "job_id": job_id,
                "trust_score": 90,
                "trust_category": "legit",
                "caution_trust": False,
                "red_flags": [],
                "fit_score": 86,
                "auth_tag": "keep_remote",
                "route": ROUTE_PATH_A,
                "safe_comp_label": "Meets Path A target",
                "path_b_signals": [],
                "missing_skills": ["Kubernetes"],
                "rationale": "Strong telemetry and Python alignment.",
                "disclosed_salary_text": "$120,000/yr",
                "profile_version": 1,
                "draft": {
                    "bullets": [
                        {
                            "text": "Monitored distributed telemetry across 120 field sites over 2 years.",
                            "source_claim_ids": ["work_telemetry_01"],
                        }
                    ],
                    "outreach_message": "Hi SensorCo team, I reduced manual alarm triage overhead by 30% across 120 field sites.",
                    "linkedin_search_query": f'"Head of Data" "{company}"',
                },
            }
        ],
        now=now,
    )
    return job_id


def test_webhook_ed25519_ping_and_401():
    sk = SigningKey.generate()
    pub_hex = sk.verify_key.encode().hex()
    client = TestClient(create_webhook_app(public_key=pub_hex))

    ping_body = json.dumps({"type": 1}).encode("utf-8")
    headers = _sign(sk, "1700000000", ping_body)

    r_root = client.post("/", content=ping_body, headers=headers)
    assert r_root.status_code == 200
    assert r_root.json() == {"type": 1}

    r_sub = client.post("/interactions", content=ping_body, headers=headers)
    assert r_sub.status_code == 200
    assert r_sub.json() == {"type": 1}

    bad_headers = {"X-Signature-Ed25519": "00" * 64, "X-Signature-Timestamp": "1700000000"}
    assert client.post("/", content=ping_body, headers=bad_headers).status_code == 401

    tampered_body = json.dumps({"type": 1, "extra": 1}).encode("utf-8")
    assert client.post("/", content=tampered_body, headers=headers).status_code == 401
    assert client.post("/", content=ping_body).status_code == 401


def test_webhook_button_click_and_slash_commands_defer():
    sk = SigningKey.generate()
    pub_hex = sk.verify_key.encode().hex()
    spawned_actions: list[tuple[str, int, str]] = []
    spawned_cmds: list[tuple[str, dict[str, Any], str, str]] = []
    client = TestClient(
        create_webhook_app(
            public_key=pub_hex,
            spawn_action=lambda a, jid, tok: spawned_actions.append((a, jid, tok)),
            spawn_command=lambda name, opts, ch, tok: spawned_cmds.append((name, opts, ch, tok)),
        )
    )

    click_body = json.dumps(
        {"type": 3, "token": "inter-tok-42", "data": {"custom_id": "approve:42"}}
    ).encode("utf-8")
    resp = client.post("/", content=click_body, headers=_sign(sk, "1700000100", click_body))
    assert resp.status_code == 200 and resp.json() == {"type": 6}
    assert spawned_actions == [("approve", 42, "inter-tok-42")]

    slash_body = json.dumps(
        {
            "type": 2,
            "channel_id": "ch-1",
            "token": "slash-tok",
            "data": {"name": "stats", "options": []},
        }
    ).encode("utf-8")
    s_resp = client.post("/", content=slash_body, headers=_sign(sk, "1700000105", slash_body))
    assert s_resp.status_code == 200 and s_resp.json() == {"type": 5}
    assert spawned_cmds == [("stats", {}, "ch-1", "slash-tok")]


def test_digest_buttons_and_interactive_send():
    row_a = build_digest_components(101, ROUTE_PATH_A)
    assert [b["custom_id"] for b in row_a[0]["components"]] == ["approve:101", "skip:101", "flag_fake:101"]

    row_b = build_digest_components(202, ROUTE_PATH_B)
    assert [b["custom_id"] for b in row_b[0]["components"]] == [
        "approve:202",
        "pathb_keep:202",
        "skip:202",
        "flag_fake:202",
    ]

    posted: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        posted.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(200, json={"id": "m1"})

    async def _send() -> int:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
            return await send_discord_embeds(
                "tok",
                "chan",
                [{"title": "Card 1"}, {"title": "Card 2"}],
                components_list=[row_a, row_b],
                delay_seconds=0.0,
                client=c,
            )

    assert asyncio.run(_send()) == 2
    assert len(posted) == 2


def test_execute_button_actions_and_pdf_generation(tmp_path: Path):
    db_path = str(tmp_path / "jobs.db")
    feedback_path = tmp_path / "feedback_evals.jsonl"
    profile_path = tmp_path / "profile.json"
    profile = json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))
    profile_path.write_text(json.dumps(profile), encoding="utf-8")

    jid1 = _seed_job_with_eval(db_path, external_id="j1", company="SensorCo")
    jid2 = _seed_job_with_eval(db_path, external_id="j2", company="FakeCo")

    # Direct CV PDF verification with display_location
    pdf_bytes = generate_tailored_cv_pdf(
        {
            "job_id": jid1,
            "title": "Telemetry Data Scientist",
            "company": "SensorCo",
            "description": "Python PyTorch telemetry",
            "draft": {"bullets": [{"text": "Monitored distributed telemetry across 120 field sites over 2 years."}]},
        },
        profile,
    )
    assert pdf_bytes.startswith(b"%PDF-1.4")
    import io

    extracted = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(pdf_bytes)).pages)
    assert "Alex Rivera" in extracted
    assert "Remote (UTC+0 / EU-US overlap)" in extracted

    requests_log: list[tuple[str, str]] = []
    commits = 0

    def discord_handler(req: httpx.Request) -> httpx.Response:
        requests_log.append((req.method, str(req.url)))
        return httpx.Response(200, json={"id": "msg_1"})

    def on_saved() -> None:
        nonlocal commits
        commits += 1

    env = {
        "DISCORD_APPLICATION_ID": "app-123",
        "DISCORD_BOT_TOKEN": "bot-tok",
        "DISCORD_OUTREACH_CHANNEL_ID": "outreach-chan",
    }

    async def _run() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(discord_handler)) as dc:
            await execute_button_action(
                "approve",
                jid1,
                "tok-1",
                db_path=db_path,
                feedback_path=feedback_path,
                profile_path=profile_path,
                env=env,
                discord_client=dc,
                on_saved=on_saved,
            )
            await execute_button_action(
                "outreach_sent",
                jid1,
                "tok-2",
                db_path=db_path,
                feedback_path=feedback_path,
                profile_path=profile_path,
                env=env,
                discord_client=dc,
                on_saved=on_saved,
            )
            await execute_button_action(
                "flag_fake",
                jid2,
                "tok-3",
                db_path=db_path,
                feedback_path=feedback_path,
                profile_path=profile_path,
                env=env,
                discord_client=dc,
                on_saved=on_saved,
            )
            await execute_button_action(
                "skip",
                jid2,
                "tok-4",
                db_path=db_path,
                feedback_path=feedback_path,
                profile_path=profile_path,
                env=env,
                discord_client=dc,
                on_saved=on_saved,
            )

    asyncio.run(_run())
    assert commits == 4
    assert any(m == "POST" and "outreach-chan" in u for m, u in requests_log)
    assert len([1 for m, u in requests_log if m == "PATCH" and "/messages/@original" in u]) == 4


def test_slash_commands_stats_jobs_and_ask(tmp_path: Path):
    db_path = str(tmp_path / "slash.db")
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        (ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    jid = _seed_job_with_eval(db_path, external_id="s1", company="SensorCo")

    replies: list[dict[str, Any]] = []

    def dc_handler(req: httpx.Request) -> httpx.Response:
        replies.append(json.loads(req.content.decode("utf-8")) if req.content else {})
        return httpx.Response(200, json={"id": "ok"})

    def llm_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": f"Job #{jid} is a strong match at SensorCo."}}]},
        )

    env = {"DISCORD_APPLICATION_ID": "app-1"}

    async def _run() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(dc_handler)) as dc,
            PrivateLLMClient(
                base_url="https://private-llm.modal.run",
                api_key="tok",
                transport=httpx.MockTransport(llm_handler),
            ) as llm,
        ):
            r_stats = await execute_slash_command(
                "stats", {}, "ch1", "tok1", db_path=db_path, profile_path=profile_path, env=env, discord_client=dc
            )
            r_jobs = await execute_slash_command(
                "jobs", {"search": "SensorCo"}, "ch1", "tok2", db_path=db_path, profile_path=profile_path, env=env, discord_client=dc
            )
            r_ask = await execute_slash_command(
                "ask",
                {"question": f"Tell me about #{jid}"},
                "ch1",
                "tok3",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                env=env,
                discord_client=dc,
            )
            return r_stats, r_jobs, r_ask

    s_res, j_res, a_res = asyncio.run(_run())
    assert s_res["ok"] is True
    assert j_res["ok"] is True and j_res["count"] == 1
    assert a_res["ok"] is True and a_res["referenced_job_ids"] == [jid]


def test_outreach_reminders_day5_day12_and_stop_on_reply(tmp_path: Path):
    db_path = str(tmp_path / "crm.db")
    j_day4 = _seed_job_with_eval(db_path, external_id="d4", company="CoDay4")
    j_day5 = _seed_job_with_eval(db_path, external_id="d5", company="CoDay5")
    j_day12 = _seed_job_with_eval(db_path, external_id="d12", company="CoDay12")
    j_rep = _seed_job_with_eval(db_path, external_id="rep", company="CoReplied")

    now = datetime(2026, 12, 20, 17, 0, tzinfo=timezone.utc)
    for jid, co in ((j_day4, "CoDay4"), (j_day5, "CoDay5"), (j_day12, "CoDay12"), (j_rep, "CoReplied")):
        upsert_outreach_draft(db_path, jid, co, "ML Engineer", now=now - timedelta(days=20))

    mark_outreach_sent(db_path, j_day4, now=now - timedelta(days=4))
    mark_outreach_sent(db_path, j_day5, now=now - timedelta(days=5, hours=1))
    mark_outreach_sent(db_path, j_day12, now=now - timedelta(days=12, hours=1))
    mark_outreach_sent(db_path, j_rep, now=now - timedelta(days=15))
    mark_outreach_replied(db_path, j_rep, now=now - timedelta(days=10))

    posted_msgs: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        posted_msgs.append(json.loads(req.content.decode("utf-8"))["content"])
        return httpx.Response(200, json={"id": "m"})

    env = {"DISCORD_BOT_TOKEN": "tok", "DISCORD_OUTREACH_CHANNEL_ID": "outreach-chan"}

    async def _run() -> tuple[dict[str, int], dict[str, int]]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as dc:
            r1 = await run_outreach_reminders(db_path=db_path, now=now, env=env, discord_client=dc)
            r2 = await run_outreach_reminders(db_path=db_path, now=now + timedelta(hours=1), env=env, discord_client=dc)
            return r1, r2

    res1, res2 = asyncio.run(_run())
    assert res1 == {"checked": 3, "day5_sent": 1, "day12_closed": 1}
    assert res2 == {"checked": 2, "day5_sent": 0, "day12_closed": 0}
    assert len(posted_msgs) == 2


def test_sunday_growth_agent_metrics_and_sprint(tmp_path: Path):
    db_path = str(tmp_path / "growth.db")
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        (ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    skills_md = tmp_path / "skills_assessment.md"
    skills_md.write_text("- Gap: Kubernetes & Kafka streaming", encoding="utf-8")

    now = datetime(2026, 12, 20, 17, 0, tzinfo=timezone.utc)
    init_db(db_path)
    upsert_jobs(
        [
            NormalizedJob(source="greenhouse", external_id="g1", url="https://e.com/1", company="A", title="MLE"),
            NormalizedJob(source="greenhouse", external_id="g2", url="https://e.com/2", company="B", title="DS"),
        ],
        db_path=db_path,
        now=now - timedelta(days=2),
    )
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE jobs SET shortlisted = 1, processed_at = ?", ((now - timedelta(days=1)).isoformat(),))
        conn.commit()
        ids = [r[0] for r in conn.execute("SELECT id FROM jobs ORDER BY id").fetchall()]

    save_evaluations_and_drafts(
        db_path,
        [
            {
                "job_id": ids[0],
                "trust_score": 88,
                "trust_category": "legit",
                "route": ROUTE_STRETCH,
                "safe_comp_label": "Comp undisclosed",
                "missing_skills": ["Kubernetes", "Kafka"],
            },
            {
                "job_id": ids[1],
                "trust_score": 90,
                "trust_category": "legit",
                "route": ROUTE_PATH_A,
                "safe_comp_label": "Above target",
                "missing_skills": ["kubernetes"],
            },
        ],
        now=now - timedelta(days=1),
    )
    set_application_status(db_path, ids[0], "approved", now=now - timedelta(days=1))

    def llm_handler(_: httpx.Request) -> httpx.Response:
        sprint = WeeklyGrowthSprint(
            focus_skills=["Kubernetes"],
            micro_project_title="Containerize FastAPI telemetry consumer on kind",
            micro_project_steps=["Write Dockerfile + K8s Deployment", "Deploy locally"],
            estimated_hours=6,
            rationale="Kubernetes appeared twice in 14d missing skills.",
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": sprint.model_dump_json()}}]})

    def dc_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "g1"})

    env = {"DISCORD_BOT_TOKEN": "tok", "DISCORD_GROWTH_CHANNEL_ID": "growth-chan"}

    async def _run() -> dict[str, Any]:
        async with (
            PrivateLLMClient(
                base_url="https://private-llm.modal.run",
                api_key="k",
                transport=httpx.MockTransport(llm_handler),
            ) as llm,
            httpx.AsyncClient(transport=httpx.MockTransport(dc_handler)) as dc,
        ):
            return await run_weekly_growth_review(
                db_path=db_path,
                profile_path=str(profile_path),
                skills_assessment_path=skills_md,
                llm_client=llm,
                discord_client=dc,
                env=env,
                now=now,
            )

    res = asyncio.run(_run())
    assert res["metrics"]["top_missing_skills"][0]["skill"].lower() == "kubernetes"
    assert res["metrics"]["top_missing_skills"][0]["count"] == 2
    assert res["sprint"]["focus_skills"] == ["Kubernetes"]
