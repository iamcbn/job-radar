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


def test_cv_and_cover_letter_filenames_and_first_surname():
    from services.job_agent.cv_pdf import (
        build_cover_letter_filename,
        build_tailored_cv_filename,
        format_first_and_surname,
    )

    assert format_first_and_surname("DOE, JANE MARIE") == "Jane Doe"
    assert format_first_and_surname("Jane Marie Doe") == "Jane Doe"
    assert (
        build_tailored_cv_filename("Melotech", "Data Scientist", 42, candidate_name="DOE, JANE MARIE")
        == "Jane_Doe_Data_Scientist_Melotech.pdf"
    )
    assert (
        build_cover_letter_filename("Melotech", "Data Scientist", 42, candidate_name="DOE, JANE MARIE")
        == "Jane_Doe_Cover_Letter_Data_Scientist_Melotech.pdf"
    )
    assert (
        build_tailored_cv_filename("PostHog", "AI Research Engineer", 7, candidate_name="")
        == "CV_PostHog_AI_Research_Engineer.pdf"
    )


def test_parse_resume_structure_and_lossless_sync_excludes_phone(tmp_path: Path):
    from services.job_agent.profile_sync import parse_resume_structure, sync_profile_from_discord
    from services.job_agent.schemas import ProfileClaim, ProfileUpdateDraft

    sample_cv = """DOE, JANE MARIE

Toronto, Canada | +1-555-010-9999 | jane.doe@example.com | LinkedIn | GitHub | Portfolio

PROFESSIONAL SUMMARY

Data and ML Scientist building end-to-end AI systems from data pipelines to deployed APIs.

SKILLS

Languages & Libraries: Python, SQL, Pandas, Scikit-learn
ML & AI: NLP, RAG, Anomaly Detection
MLOps & Deployment: FastAPI, Docker, Git & GitHub

WORK EXPERIENCE

GridWatch | Remote Monitoring System Analyst    Jun. 2024 – Present
Analyze, monitor, and ensure RMS of ~550 sites are up to standard.
• Built an automation system capturing faults across sites with 85% efficiency, reducing detection time by 80%.

NovaBio | Digital Marketing Associate      Mar. 2023 – May 2024
Initiated, maintained, and analyzed marketing campaigns.
• Planned and analysed multi-channel campaigns, improving lead generation by 27%.

COMMUNITY & LEADERSHIP

Data Science Lead (Volunteer) — Open Data Guild     | Jan. 2026 – Present
• Mentor members through structured Q&A sessions.

PROJECTS

Media Recommendation System (In Progress) | GitHub
Stack: Python, FastAPI, Sentence Transformers, Docker
• Built a two-stage neural retrieval pipeline using MiniLM sentence embeddings and FastText for
candidate retrieval, followed by a cross-encoder ranking model.
• Served recommendations through a FastAPI backend; currently containerizing the full system with
Docker and migrating to PostgreSQL.

EDUCATION

Open Tech University | Master of Information Technology (AI)
In View

State University | Bachelor of Science, Biochemistry
Second Class Upper Division | GPA: 4.05/5.00

ACHIEVEMENTS AND CERTIFICATION

• Data Science Associate – CertOrg (February 21, 2025)
"""

    parsed = parse_resume_structure(
        sample_cv,
        pdf_links=[
            "mailto:jane.doe@example.com",
            "http://www.linkedin.com/in/jane-doe",
            "http://github.com/janedoe",
            "https://github.com/janedoe/media-recommender",
        ],
        pdf_author="Jane Doe",
        filename="Jane_Doe_CV.pdf",
    )
    assert parsed["name"] == "Jane Doe"
    assert parsed["email"] == "jane.doe@example.com"
    assert "phone" not in parsed
    assert parsed["location"] == "Toronto, Canada"
    assert parsed["links"]["linkedin"] == "https://www.linkedin.com/in/jane-doe"
    assert parsed["links"]["github"] == "https://github.com/janedoe"
    assert len(parsed["skill_groups"]) == 3
    assert "ML & AI" not in parsed["skills"]
    assert len(parsed["experience"]) == 2
    assert len(parsed["projects"]) == 1
    assert len(parsed["projects"][0]["highlights"]) == 2
    assert len(parsed["leadership"]) == 1
    assert len(parsed["education"]) == 2
    assert len(parsed["certifications"]) == 1

    profile_path = tmp_path / "profile.json"
    init_p = json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))
    init_p["profile_version"] = 1
    init_p["phone"] = "+1-555-010-9999"
    profile_path.write_text(json.dumps(init_p), encoding="utf-8")

    def dc_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if req.method == "GET" and "/messages?" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "msg_cv_1",
                        "content": "!profile https://github.com/janedoe https://janedoe.example.dev/",
                        "attachments": [
                            {
                                "filename": "Jane_Doe_CV.txt",
                                "url": "https://cdn.discordapp.com/attachments/1/2/Jane_Doe_CV.txt",
                                "size": len(sample_cv),
                            }
                        ],
                    }
                ],
            )
        if url.startswith("https://cdn.discordapp.com/"):
            return httpx.Response(200, text=sample_cv)
        if url.startswith("https://api.github.com/users/janedoe/repos"):
            return httpx.Response(200, json=[])
        if url.startswith("https://janedoe.example.dev/"):
            return httpx.Response(200, text="<html><body><p>[REPLACE: unfinished]</p></body></html>")
        return httpx.Response(404)

    def llm_handler(_: httpx.Request) -> httpx.Response:
        draft = ProfileUpdateDraft(
            name="",
            email="",
            phone="+1-555-010-9999",
            location="Toronto, Canada",
            candidate_summary="Data Scientist.",
            skills=["Deployment", "Python"],
            experience=[],
            projects=[],
            claims=[
                ProfileClaim(id="bad", category="project", text="[REPLACE: unfinished]"),
                ProfileClaim(id="work_01", category="work_experience", text="Built an automation system capturing faults across sites with 85% efficiency, reducing detection time by 80%."),
            ],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": draft.model_dump_json()}}]})

    env = {"DISCORD_BOT_TOKEN": "tok", "DISCORD_CHAT_CHANNEL_ID": "chat-1"}

    async def _sync():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(dc_handler)) as http,
            PrivateLLMClient(
                base_url="https://private-llm.modal.run",
                api_key="k",
                transport=httpx.MockTransport(llm_handler),
            ) as llm,
        ):
            return await sync_profile_from_discord(
                profile_path=str(profile_path),
                llm_client=llm,
                http_client=http,
                env=env,
                post_summary=False,
            )

    res = asyncio.run(_sync())
    assert res["updated"] is True
    saved = json.loads(profile_path.read_text(encoding="utf-8"))
    assert saved["name"] == "Jane Doe"
    assert "phone" not in saved
    assert len(saved["experience"]) == 2
    assert len(saved["projects"]) == 1
    assert "Deployment" not in saved["skills"]
    assert all("[REPLACE:" not in c["text"] for c in saved["claims"])


def test_faithful_cv_pdf_and_grounded_cover_letter_approve_and_ask(tmp_path: Path):
    import io
    from pypdf import PdfReader
    from services.job_agent.agents.tailor_agent import generate_cover_letter_with_grounding
    from services.job_agent.cv_pdf import generate_cover_letter_pdf
    from services.job_agent.discord_bot.chat_assistant import execute_slash_command
    from services.job_agent.schemas import CoverLetterDraft

    db_path = str(tmp_path / "cl.db")
    jid = _seed_job_with_eval(db_path, external_id="cl-radar-1", company="Melotech")
    profile = json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))
    profile["name"] = "DOE, JANE MARIE"
    profile["phone"] = "+1-555-010-9999"
    profile["display_location"] = "Remote (EST / EU overlap)"
    profile["email"] = "jane.doe@example.com"
    profile["links"] = {
        "linkedin": "https://www.linkedin.com/in/jane-doe",
        "github": "https://github.com/janedoe",
        "portfolio": "https://janedoe.example.dev/",
    }
    profile["skill_groups"] = {"Languages": ["Python", "SQL"], "ML & AI": ["Anomaly Detection", "RAG"]}
    profile["leadership"] = [{"role": "Mentor", "organization": "OpenData", "period": "2025 - Present", "highlights": ["Mentored fellows."]}]
    profile["certifications"] = ["Data Science Cert (2025)"]
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")

    # 1. Direct CV PDF excludes phone & renders faithful sections + metadata
    cv_bytes = generate_tailored_cv_pdf(
        {"job_id": jid, "title": "Data Scientist", "company": "Melotech", "description": "Python Anomaly Detection"},
        profile,
        env={"CANDIDATE_PHONE": "+1-555-010-8888"},
    )
    cv_reader = PdfReader(io.BytesIO(cv_bytes))
    assert cv_reader.metadata["/Title"] == "Jane Doe - Data Scientist - Melotech"
    assert cv_reader.metadata["/Author"] == "Jane Doe"
    assert cv_reader.metadata["/Creator"] == "Jane Doe"
    cv_text = "\n".join(p.extract_text() or "" for p in cv_reader.pages)
    assert "Jane Doe" in cv_text
    assert "Data Scientist - Melotech" in cv_text
    assert "555-010" not in cv_text
    assert "WORK EXPERIENCE" in cv_text or "EXPERIENCE" in cv_text or "PROJECTS" in cv_text
    assert "COMMUNITY & LEADERSHIP" in cv_text
    assert "ACHIEVEMENTS AND CERTIFICATIONS" in cv_text
    cv_uris = [
        str(annot.get_object()["/A"]["/URI"])
        for page in cv_reader.pages
        for annot in (page.get("/Annots") or [])
    ]
    assert "mailto:jane.doe@example.com" in cv_uris
    assert "https://www.linkedin.com/in/jane-doe" in cv_uris
    assert "https://github.com/janedoe" in cv_uris
    assert "https://janedoe.example.dev/" in cv_uris

    # 2. Grounded cover letter retry + PDF rendering + approve & /ask multi-attachment
    attempts = 0
    dc_calls: list[tuple[str, str, bytes]] = []
    cl_system_prompts: list[str] = []

    def dc_handler(req: httpx.Request) -> httpx.Response:
        dc_calls.append((req.method, str(req.url), req.content))
        return httpx.Response(200, json={"id": "ok"})

    def llm_handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        body = json.loads(req.content.decode("utf-8"))
        if "response_format" in body:
            cl_system_prompts.append(body["messages"][0]["content"])
            attempts += 1
            if attempts == 1:
                bad = CoverLetterDraft(
                    greeting="Dear Melotech Hiring Team,",
                    paragraphs=[
                        "Applying for Data Scientist at Melotech.",
                        "I delivered 99% uptime improvement in telemetry.",
                    ],
                    closing="Sincerely,",
                    source_claim_ids=["work_telemetry_01"],
                )
                return httpx.Response(200, json={"choices": [{"message": {"content": bad.model_dump_json()}}]})
            good = CoverLetterDraft(
                greeting="Dear Melotech Hiring Team,",
                paragraphs=[
                    "I am excited to apply for the Data Scientist role at Melotech.",
                    "I monitored IoT telemetry across 120 field sites over 2 years.",
                    "Based in Remote (EST / EU overlap), I look forward to speaking with you.",
                ],
                closing="Sincerely,",
                source_claim_ids=["work_telemetry_01"],
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": good.model_dump_json()}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": f"Prepared cover letter for #{jid}."}}]})

    env = {
        "DISCORD_APPLICATION_ID": "app-1",
        "DISCORD_BOT_TOKEN": "bot-tok",
        "DISCORD_OUTREACH_CHANNEL_ID": "outreach-chan",
    }

    async def _run():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(dc_handler)) as dc,
            PrivateLLMClient(
                base_url="https://private-llm.modal.run",
                api_key="tok",
                transport=httpx.MockTransport(llm_handler),
            ) as llm,
        ):
            letter = await generate_cover_letter_with_grounding(
                {"job_id": jid, "title": "Data Scientist", "company": "Melotech", "description": "Python telemetry"},
                profile,
                llm_client=llm,
            )
            cl_pdf = generate_cover_letter_pdf(
                {"job_id": jid, "title": "Data Scientist", "company": "Melotech"},
                profile,
                letter,
                env={"CANDIDATE_PHONE": "+1-555-010-8888"},
            )
            r_app = await execute_button_action(
                "approve",
                jid,
                "tok-app",
                db_path=db_path,
                feedback_path=tmp_path / "fb.jsonl",
                profile_path=profile_path,
                env=env,
                discord_client=dc,
                llm_client=llm,
            )
            r_ask = await execute_slash_command(
                "ask",
                {"question": f"Write a cover letter for #{jid}"},
                "chat-1",
                "tok-ask",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                discord_client=dc,
                env=env,
            )
            return letter, cl_pdf, r_app, r_ask

    letter, cl_pdf, r_app, r_ask = asyncio.run(_run())
    assert attempts >= 2
    assert letter["grounding_failed"] is False
    cl_reader = PdfReader(io.BytesIO(cl_pdf))
    assert cl_reader.metadata["/Title"] == "Jane Doe - Cover Letter - Data Scientist - Melotech"
    assert cl_reader.metadata["/Author"] == "Jane Doe"
    assert cl_reader.metadata["/Creator"] == "Jane Doe"
    cl_text = "\n".join(p.extract_text() or "" for p in cl_reader.pages)
    assert "555-010" not in cl_text
    assert "Remote (EST / EU overlap)" in cl_text
    cl_uris = [
        str(annot.get_object()["/A"]["/URI"])
        for page in cl_reader.pages
        for annot in (page.get("/Annots") or [])
    ]
    assert "mailto:jane.doe@example.com" in cl_uris
    assert "https://www.linkedin.com/in/jane-doe" in cl_uris
    assert "https://github.com/janedoe" in cl_uris
    assert "https://janedoe.example.dev/" in cl_uris

    assert r_app["ok"] is True
    outreach_posts = [body for m, u, body in dc_calls if m == "POST" and "outreach-chan" in u]
    assert b"Jane_Doe_Telemetry_Data_Scientist_Melotech.pdf" in outreach_posts[0]
    assert b"Jane_Doe_Cover_Letter_Telemetry_Data_Scientist_Melotech.pdf" in outreach_posts[0]

    assert r_ask["attached_cover_letter"] is True
    assert r_ask["attached_cv"] is False
    cl_patch = [body for m, u, body in dc_calls if m == "PATCH" and "tok-ask" in u][0]
    assert b"Jane_Doe_Cover_Letter_Telemetry_Data_Scientist_Melotech.pdf" in cl_patch
    assert b"I monitored IoT telemetry across 120 field sites over 2 years." in cl_patch
    assert b"Prepared cover letter for" not in cl_patch
    assert any("RELEVANCE FILTER" in p for p in cl_system_prompts)


def test_cv_tailored_summary_project_links_caps_and_github_merge(tmp_path: Path):
    import io
    from pypdf import PdfReader
    from services.job_agent.agents.tailor_agent import tailor_job_with_grounding
    from services.job_agent.cv_pdf import generate_tailored_cv_pdf
    from services.job_agent.db import get_job_full, init_db, save_evaluations_and_drafts, upsert_jobs
    from services.job_agent.profile_sync import sync_profile_from_discord
    from services.job_agent.schemas import (
        NormalizedJob,
        ProfileClaim,
        ProfileProject,
        ProfileUpdateDraft,
        TailoredApplication,
    )

    profile = {
        "name": "Jane Doe",
        "location": "Toronto, Canada",
        "candidate_summary": "Biochemistry graduate exploring analytics.",
        "skills": ["Python", "FastAPI", "Anomaly Detection"],
        "experience": [
            {
                "role": "ML Engineer",
                "company": "GridWatch",
                "period": "2024 - Present",
                "highlights": [f"Telemetry highlight {i} for Python FastAPI monitoring." for i in range(1, 8)],
            }
        ],
        "projects": [
            {
                "name": "Anomaly Radar",
                "stack": "Python, FastAPI",
                "summary": "Python FastAPI anomaly detection pipeline.",
                "links": ["https://github.com/janedoe/anomaly-radar", "https://radar.example.dev"],
            },
            {
                "name": "RAG Search",
                "stack": "Python, pgvector",
                "summary": "Hybrid vector retrieval with Python.",
                "links": ["https://github.com/janedoe/rag-search"],
            },
            {
                "name": "Telemetry CLI",
                "stack": "Python",
                "summary": "Streaming FastAPI telemetry collector.",
                "links": ["https://github.com/janedoe/telemetry-cli"],
            },
            {
                "name": "Wetlab Assay Tracker",
                "stack": "Excel",
                "summary": "Unrelated wetlab bench log.",
                "links": ["https://github.com/janedoe/wetlab-log"],
            },
        ],
    }
    pdf_bytes = generate_tailored_cv_pdf(
        {
            "job_id": 99,
            "title": "ML Engineer",
            "company": "Melotech",
            "description": "Python FastAPI anomaly detection",
            "draft": {
                "tailored_summary": "ML Engineer building Python and FastAPI anomaly detection services.",
                "bullets": [],
            },
        },
        profile,
    )
    reader = PdfReader(io.BytesIO(pdf_bytes))
    text = "\n".join(p.extract_text() or "" for p in reader.pages)
    assert "ML Engineer building Python and FastAPI anomaly detection services." in text
    assert "Biochemistry graduate" not in text
    assert "Anomaly Radar" in text
    assert "Wetlab Assay Tracker" not in text
    assert sum(1 for i in range(1, 8) if f"Telemetry highlight {i}" in text) == 5
    uris = [
        str(annot.get_object()["/A"]["/URI"])
        for page in reader.pages
        for annot in (page.get("/Annots") or [])
    ]
    assert "https://github.com/janedoe/anomaly-radar" in uris
    assert "https://radar.example.dev" in uris
    assert "https://github.com/janedoe/wetlab-log" not in uris

    sample_cv = (
        "JANE DOE\njane@example.com\n\n"
        "PROJECTS\n"
        "Anime Recommender\n"
        "- Built two-stage retrieval pipeline.\n"
    )
    profile_path = tmp_path / "profile.json"
    profile_path.write_text("{}", encoding="utf-8")

    def dc_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/messages" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "m1",
                        "content": "!profile https://github.com/janedoe https://janedoe.example.dev/",
                        "attachments": [
                            {"filename": "cv.txt", "url": "https://cdn.discordapp.com/1/cv.txt", "size": len(sample_cv)}
                        ],
                    }
                ],
            )
        if url.startswith("https://cdn.discordapp.com/"):
            return httpx.Response(200, text=sample_cv)
        if url.startswith("https://api.github.com/users/janedoe/repos"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "anomaly-radar",
                        "description": "Real-time anomaly detector",
                        "language": "Python",
                        "topics": ["ml"],
                        "stargazers_count": 5,
                        "fork": False,
                        "html_url": "https://github.com/janedoe/anomaly-radar",
                        "homepage": "https://radar.example.dev",
                    }
                ],
            )
        if url.startswith("https://janedoe.example.dev/"):
            return httpx.Response(
                200,
                text='<html><body><a href="https://anime.example.dev">Anime Demo</a></body></html>',
            )
        return httpx.Response(404)

    def sync_llm(_: httpx.Request) -> httpx.Response:
        draft = ProfileUpdateDraft(
            name="Jane Doe",
            candidate_summary="ML Engineer.",
            skills=["Python"],
            projects=[
                ProfileProject(
                    name="Anime Recommender",
                    summary="Two-stage retrieval.",
                    stack="Python, FastAPI",
                    links=["https://anime.example.dev"],
                ),
                ProfileProject(
                    name="anomaly-radar",
                    summary="Real-time anomaly detector.",
                    stack="Python",
                    highlights=["Real-time anomaly detector built in Python."],
                    links=["https://github.com/janedoe/anomaly-radar", "https://radar.example.dev"],
                ),
            ],
            claims=[ProfileClaim(id="c1", category="project", text="Built two-stage retrieval pipeline.")],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": draft.model_dump_json()}}]})

    async def _run_sync():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(dc_handler)) as http,
            PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(sync_llm)) as llm,
        ):
            return await sync_profile_from_discord(
                profile_path=str(profile_path), llm_client=llm, http_client=http,
                env={"DISCORD_BOT_TOKEN": "tok", "DISCORD_CHAT_CHANNEL_ID": "c1"}, post_summary=False,
            )

    asyncio.run(_run_sync())
    saved = json.loads(profile_path.read_text(encoding="utf-8"))
    by_name = {p["name"]: p for p in saved["projects"]}
    assert "Anime Recommender" in by_name
    assert "https://anime.example.dev" in by_name["Anime Recommender"]["links"]
    assert "anomaly-radar" in by_name
    assert "https://github.com/janedoe/anomaly-radar" in by_name["anomaly-radar"]["links"]

    db_path = str(tmp_path / "tailor_summary.db")
    init_db(db_path)
    upsert_jobs(
        [
            NormalizedJob(
                source="remotive",
                external_id="ts1",
                url="https://example.com/jobs/1",
                company="Melotech",
                title="ML Engineer",
                location="Remote",
                is_remote=True,
                description="Python ML Engineer",
            )
        ],
        db_path=db_path,
    )
    job = get_job_full(db_path, 1)
    assert job is not None
    tailor_attempts = 0

    def tailor_llm(_: httpx.Request) -> httpx.Response:
        nonlocal tailor_attempts
        tailor_attempts += 1
        bad_or_good = TailoredApplication(
            bullets=[{"text": "Built two-stage retrieval pipeline.", "source_claim_ids": ["c1"]}],
            outreach_message="Hi Melotech team, built two-stage retrieval pipeline.",
            outreach_claim_ids=["c1"],
            linkedin_search_query='"ML" "Melotech"',
            tailored_summary=(
                "ML Engineer with 9 years of experience."
                if tailor_attempts == 1
                else "ML Engineer experienced in two-stage retrieval pipelines."
            ),
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": bad_or_good.model_dump_json()}}]})

    async def _run_tailor():
        async with PrivateLLMClient(
            base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(tailor_llm)
        ) as llm:
            return await tailor_job_with_grounding(
                {"id": 1, "company": "Melotech", "title": "ML Engineer", "description": "Python"},
                saved,
                None,
                llm,
                "m",
            )

    tr = asyncio.run(_run_tailor())
    assert tailor_attempts == 2
    assert tr.grounding_retries == 1
    assert tr.tailored_summary == "ML Engineer experienced in two-stage retrieval pipelines."
    save_evaluations_and_drafts(
        db_path,
        [
            {
                "job_id": 1,
                "trust_score": 85,
                "trust_category": "HIGH",
                "caution_trust": False,
                "red_flags": [],
                "fit_score": 88,
                "auth_tag": "Remote",
                "route": "Apply (Path A)",
                "safe_comp_label": "Disclosed",
                "path_b_signals": [],
                "missing_skills": [],
                "rationale": "Strong fit",
                "draft": {
                    "bullets": [b.model_dump() for b in tr.bullets],
                    "outreach_message": tr.outreach_message,
                    "linkedin_search_query": tr.linkedin_search_query,
                    "tailored_summary": tr.tailored_summary,
                },
            }
        ],
    )
    loaded = get_job_full(db_path, 1)
    assert loaded is not None and loaded["draft"] is not None
    assert loaded["draft"]["tailored_summary"] == "ML Engineer experienced in two-stage retrieval pipelines."


def test_profile_sync_url_allowlist_github_merge_and_edu_claims(tmp_path: Path):
    from services.job_agent.profile_sync import sync_profile_from_discord
    from services.job_agent.schemas import ProfileClaim, ProfileProject, ProfileUpdateDraft

    sample_cv = (
        "JANE DOE\njane@example.com\n\n"
        "PROJECTS\n"
        "Media Recommendation System\n"
        "Stack: Python, FastAPI\n"
        "- Built two-stage neural retrieval pipeline.\n\n"
        "Analyzing Hotel Guest Experience\n"
        "Stack: Power BI\n"
        "- Analyzed hotel guest preferences.\n\n"
        "EDUCATION\n"
        "Open Tech University | Master of Information Technology (AI)\n"
        "In View\n\n"
        "State University | BSc Biochemistry\n"
        "Completed\n"
    )
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "profile_version": 1,
                "projects": [
                    {
                        "name": "Media Recommendation System",
                        "links": ["https://media-recommender-janedoe.streamlit.app"],
                    },
                    {
                        "name": "Multi-Agent AI Job Intelligence System (Private Repo)",
                        "summary": "Private production pipeline.",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    def dc_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/messages" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "m_allow_1",
                        "content": "!profile https://github.com/janedoe",
                        "attachments": [
                            {
                                "filename": "cv.txt",
                                "url": "https://cdn.discordapp.com/1/cv.txt",
                                "size": len(sample_cv),
                            }
                        ],
                    }
                ],
            )
        if url.startswith("https://cdn.discordapp.com/"):
            return httpx.Response(200, text=sample_cv)
        if url.startswith("https://api.github.com/users/janedoe/repos"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "janedoe",
                        "description": "Profile README",
                        "language": "",
                        "topics": [],
                        "stargazers_count": 0,
                        "fork": False,
                        "html_url": "https://github.com/janedoe/janedoe",
                    },
                    {
                        "name": "media-recommender",
                        "description": "Two-stage neural recommender",
                        "language": "Python",
                        "topics": ["fastapi"],
                        "stargazers_count": 3,
                        "fork": False,
                        "html_url": "https://github.com/janedoe/media-recommender",
                    },
                    {
                        "name": "clinical-nlp-probe",
                        "description": "Probing clinical text embeddings with PyTorch",
                        "language": "Python",
                        "topics": ["pytorch", "nlp"],
                        "stargazers_count": 2,
                        "fork": False,
                        "html_url": "https://github.com/janedoe/clinical-nlp-probe",
                    },
                ],
            )
        return httpx.Response(404)

    def sync_llm(_: httpx.Request) -> httpx.Response:
        draft = ProfileUpdateDraft(
            name="Jane Doe",
            candidate_summary="ML Engineer.",
            skills=["Python"],
            projects=[
                ProfileProject(
                    name="Media Recommendation System",
                    links=[
                        "https://github.com/janedoe/media-recommender",
                        "https://media-recommender-janedoe.streamlit.app",
                    ],
                ),
                ProfileProject(
                    name="Analyzing Hotel Guest Experience",
                    links=["https://github.com/janedoe/Analyzing-Hotel-Guest-Experience"],
                ),
            ],
            claims=[ProfileClaim(id="c1", category="project", text="Built two-stage neural retrieval pipeline.")],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": draft.model_dump_json()}}]})

    async def _run():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(dc_handler)) as http,
            PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(sync_llm)) as llm,
        ):
            return await sync_profile_from_discord(
                profile_path=str(profile_path),
                llm_client=llm,
                http_client=http,
                env={"DISCORD_BOT_TOKEN": "tok", "DISCORD_CHAT_CHANNEL_ID": "c1"},
                post_summary=False,
            )

    asyncio.run(_run())
    saved = json.loads(profile_path.read_text(encoding="utf-8"))
    by_name = {p["name"]: p for p in saved["projects"]}
    assert by_name["Media Recommendation System"]["links"] == ["https://github.com/janedoe/media-recommender"]
    assert by_name["Analyzing Hotel Guest Experience"]["links"] == []
    assert "clinical-nlp-probe" in by_name
    assert by_name["clinical-nlp-probe"]["links"] == ["https://github.com/janedoe/clinical-nlp-probe"]
    assert "Multi-Agent AI Job Intelligence System (Private Repo)" in by_name
    assert "janedoe" not in by_name
    edu_claims = [c["text"] for c in saved["claims"] if c["category"] == "education"]
    assert any("Master of Information Technology (AI)" in t and "Biochemistry" not in t for t in edu_claims)


def test_rank_projects_prefers_ml_github_over_verbose_powerbi():
    import io
    from pypdf import PdfReader
    from services.job_agent.cv_pdf import generate_tailored_cv_pdf, rank_projects_for_job

    projects = [
        {
            "name": "Analyzing Hotel Guest Experience",
            "stack": "Power BI",
            "highlights": [
                "Analyzed hotel guest preferences, feedback, and booking trends to surface actionable insights for operational decision-making and customer satisfaction improvement."
            ],
            "links": ["https://github.com/janedoe/Hotel-Guests-Analysis"],
        },
        {
            "name": "Media Recommender",
            "stack": "Python, FastAPI, Sentence Transformers",
            "summary": "Two-stage neural retrieval API.",
            "links": ["https://github.com/janedoe/media-recommender"],
        },
        {
            "name": "Clinical NLP Probing",
            "stack": "Python, PyTorch",
            "summary": "Transformer representation probing.",
            "links": ["https://github.com/janedoe/clinical-nlp"],
        },
        {
            "name": "Protein Embedding Compression",
            "stack": "Python, PyTorch, Embeddings",
            "summary": "Vector retrieval and compression.",
            "links": ["https://github.com/janedoe/protein-compression"],
        },
    ]
    jd = (
        "Data Scientist role building Python ML models, PyTorch embeddings, FastAPI inference APIs, "
        "and delivering actionable insights for operational decision-making and customer satisfaction improvement."
    )
    ranked = rank_projects_for_job(projects, jd, profile_skills=["Python", "PyTorch", "FastAPI", "Embeddings"])
    top3_names = [p["name"] for p in ranked[:3]]
    assert "Analyzing Hotel Guest Experience" not in top3_names
    assert set(top3_names) == {"Media Recommender", "Clinical NLP Probing", "Protein Embedding Compression"}

    pdf_bytes = generate_tailored_cv_pdf(
        {
            "job_id": 50,
            "title": "Data Scientist",
            "company": "Melotech",
            "description": jd,
            "draft": {"tailored_summary": "Data Scientist focused on Python and PyTorch ML systems.", "bullets": []},
        },
        {
            "name": "Jane Doe",
            "skills": ["Python", "PyTorch", "FastAPI", "Embeddings"],
            "projects": projects,
        },
    )
    reader = PdfReader(io.BytesIO(pdf_bytes))
    text = "\n".join(p.extract_text() or "" for p in reader.pages)
    assert "Analyzing Hotel Guest Experience" not in text
    uris = [
        str(annot.get_object()["/A"]["/URI"])
        for page in reader.pages
        for annot in (page.get("/Annots") or [])
    ]
    assert "https://github.com/janedoe/media-recommender" in uris


def test_non_bio_jd_filters_biochemistry_and_highlights_masters():
    from services.job_agent.agents.tailor_agent import (
        _filter_profile_for_jd,
        fallback_tailored_summary,
        generate_cover_letter_with_grounding,
        generate_tailored_summary_with_grounding,
    )
    from services.job_agent.schemas import CoverLetterDraft, TailoredSummaryDraft

    profile = {
        "name": "Jane Doe",
        "candidate_summary": "Data and ML Scientist with a background in biochemistry building AI systems.",
        "skills": ["Python", "PyTorch", "FastAPI", "Biochemistry"],
        "education": [
            {"degree": "Master of Information Technology (AI)", "institution": "Open Tech University", "status": "In View"},
            {"degree": "BSc Biochemistry", "institution": "State University", "status": "Completed"},
        ],
        "experience": [
            {"role": "RMS System Analyst", "company": "GridWatch", "period": "2024 - Present", "highlights": ["Built Python anomaly detection pipelines."]}
        ],
        "projects": [{"name": "Media Recommender", "stack": "Python, FastAPI", "summary": "Two-stage retrieval API."}],
        "claims": [
            {"id": "work_grid_01", "category": "experience", "text": "Built Python anomaly detection pipelines at GridWatch."},
            {"id": "edu_mtu_01", "category": "education", "text": "Master of Information Technology (AI) at Open Tech University."},
            {"id": "edu_bio_01", "category": "education", "text": "BSc Biochemistry at State University."},
        ],
    }
    melotech_job = {
        "company": "Melotech",
        "title": "Data Scientist",
        "description": "Revolutionize media and entertainment with Python ML models and cultural data pipelines.",
    }

    ctx, claims = _filter_profile_for_jd(melotech_job, profile)
    assert "candidate_summary" not in ctx
    assert all("biochem" not in json.dumps(ed).lower() for ed in ctx["education"])
    assert all("biochem" not in c["text"].lower() for c in claims)
    assert "biochem" not in fallback_tailored_summary(melotech_job, profile).lower()

    cl_attempts = 0
    sum_attempts = 0

    def llm_handler(req: httpx.Request) -> httpx.Response:
        nonlocal cl_attempts, sum_attempts
        body = json.loads(req.content.decode("utf-8"))
        sys_prompt = body["messages"][0]["content"]
        if "CoverLetterDraft" in sys_prompt:
            cl_attempts += 1
            draft = CoverLetterDraft(
                greeting="Dear Melotech Hiring Team,",
                paragraphs=[
                    (
                        "My background in biochemistry and AI makes me a strong fit for Melotech."
                        if cl_attempts == 1
                        else "Pursuing a Master of Information Technology (AI) and building Python ML systems prepares me for Melotech."
                    ),
                    "At GridWatch, I built Python anomaly detection pipelines and deployed FastAPI retrieval services.",
                    "I look forward to contributing to Melotech.",
                ],
                closing="Sincerely,",
                source_claim_ids=["work_grid_01", "edu_mtu_01"],
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": draft.model_dump_json()}}]})
        sum_attempts += 1
        s_draft = TailoredSummaryDraft(
            tailored_summary=(
                "Data Scientist with a background in biochemistry and Python."
                if sum_attempts == 1
                else "Data Scientist pursuing Master of Information Technology (AI) with Python anomaly detection experience."
            ),
            source_claim_ids=["work_grid_01", "edu_mtu_01"],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": s_draft.model_dump_json()}}]})

    async def _run():
        async with PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(llm_handler)) as llm:
            cl = await generate_cover_letter_with_grounding(melotech_job, profile, llm_client=llm)
            sm = await generate_tailored_summary_with_grounding(melotech_job, profile, llm_client=llm)
            return cl, sm

    cl_res, sm_res = asyncio.run(_run())
    assert cl_attempts == 2
    assert sum_attempts == 2
    joined_cl = " ".join(cl_res["paragraphs"])
    assert "biochemistry" not in joined_cl.lower()
    assert "Master of Information Technology (AI)" in joined_cl
    assert "biochemistry" not in sm_res.lower()
    assert "Master of Information Technology (AI)" in sm_res


def test_on_demand_tailored_summary_on_approve_and_ask(tmp_path: Path):
    import io
    from pypdf import PdfReader
    from services.job_agent.db import get_job_full, init_db, save_evaluations_and_drafts, upsert_jobs
    from services.job_agent.discord_bot.chat_assistant import execute_slash_command
    from services.job_agent.discord_bot.webhook import execute_button_action
    from services.job_agent.schemas import CoverLetterDraft, NormalizedJob, TailoredSummaryDraft

    db_path = str(tmp_path / "ondemand_summary.db")
    init_db(db_path)
    upsert_jobs(
        [
            NormalizedJob(
                source="remotive",
                external_id="od1",
                url="https://example.com/jobs/od1",
                company="Melotech",
                title="Data Scientist",
                location="Remote",
                is_remote=True,
                description="Python ML pipelines for media analytics.",
            ),
            NormalizedJob(
                source="remotive",
                external_id="od2",
                url="https://example.com/jobs/od2",
                company="MediaFlow",
                title="ML Engineer",
                location="Remote",
                is_remote=True,
                description="Python FastAPI retrieval systems.",
            ),
        ],
        db_path=db_path,
    )
    save_evaluations_and_drafts(
        db_path,
        [
            {
                "job_id": 1,
                "trust_score": 88,
                "trust_category": "legit",
                "fit_score": 82,
                "auth_tag": "keep_remote",
                "route": ROUTE_PATH_A,
                "safe_comp_label": "Disclosed",
                "rationale": "Strong fit",
                "draft": {"bullets": [], "outreach_message": "", "linkedin_search_query": '"Data Scientist" "Melotech"'},
            },
            {
                "job_id": 2,
                "trust_score": 88,
                "trust_category": "legit",
                "fit_score": 82,
                "auth_tag": "keep_remote",
                "route": ROUTE_PATH_A,
                "safe_comp_label": "Disclosed",
                "rationale": "Strong fit",
                "draft": {"bullets": [], "outreach_message": "", "linkedin_search_query": '"ML Engineer" "MediaFlow"'},
            },
        ],
    )
    profile = {
        "name": "Jane Doe",
        "candidate_summary": "Data Scientist with a background in biochemistry.",
        "skills": ["Python", "FastAPI"],
        "education": [{"degree": "Master of Information Technology (AI)", "institution": "Open Tech University"}],
        "projects": [{"name": "Media Recommender", "stack": "Python, FastAPI", "summary": "Two-stage retrieval."}],
        "claims": [{"id": "edu_mtu_01", "category": "education", "text": "Master of Information Technology (AI) at Open Tech University."}],
    }
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")

    uploaded_pdfs: list[bytes] = []

    def dc_handler(req: httpx.Request) -> httpx.Response:
        if req.method in ("POST", "PATCH"):
            uploaded_pdfs.append(req.content)
        return httpx.Response(200, json={"id": "ok"})

    def llm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        sys_prompt = body["messages"][0]["content"]
        if "TailoredSummaryDraft" in sys_prompt:
            sd = TailoredSummaryDraft(
                tailored_summary="Applied Data Scientist pursuing Master of Information Technology (AI) with Python ML delivery.",
                source_claim_ids=["edu_mtu_01"],
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": sd.model_dump_json()}}]})
        if "CoverLetterDraft" in sys_prompt:
            cl = CoverLetterDraft(
                greeting="Dear Hiring Team,",
                paragraphs=[
                    "Excited to apply for this Data Scientist role with my Master of Information Technology (AI).",
                    "Delivered Python and FastAPI retrieval workflows ready for production.",
                ],
                closing="Sincerely,",
                source_claim_ids=["edu_mtu_01"],
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": cl.model_dump_json()}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "Attached tailored CV."}}]})

    env = {
        "DISCORD_APPLICATION_ID": "app-1",
        "DISCORD_BOT_TOKEN": "bot-tok",
        "DISCORD_OUTREACH_CHANNEL_ID": "outreach-chan",
    }

    async def _run():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(dc_handler)) as dc,
            PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(llm_handler)) as llm,
        ):
            await execute_button_action(
                "approve", 1, "tok-1", db_path=db_path, feedback_path=tmp_path / "fb.jsonl",
                profile_path=profile_path, env=env, discord_client=dc, llm_client=llm,
            )
            await execute_slash_command(
                "ask", {"question": "Attach tailored CV for #2", "job_id": 2, "attach_cv": True},
                "chat-1", "tok-2", db_path=db_path, profile_path=profile_path,
                llm_client=llm, discord_client=dc, env=env,
            )

    asyncio.run(_run())
    j1 = get_job_full(db_path, 1)
    j2 = get_job_full(db_path, 2)
    assert j1 is not None and j1["draft"] is not None
    assert j2 is not None and j2["draft"] is not None
    assert "Master of Information Technology (AI)" in j1["draft"]["tailored_summary"]
    assert "Master of Information Technology (AI)" in j2["draft"]["tailored_summary"]
    joined_uploads = b"\n".join(uploaded_pdfs)
    assert b"Jane_Doe_Data_Scientist_Melotech.pdf" in joined_uploads
    assert b"Jane_Doe_ML_Engineer_MediaFlow.pdf" in joined_uploads
    pdf_start = uploaded_pdfs[-1].find(b"%PDF-1.4")
    pdf_end = uploaded_pdfs[-1].find(b"%%EOF\n", pdf_start) + 6
    cv_text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(uploaded_pdfs[-1][pdf_start:pdf_end])).pages)
    assert "Master of Information Technology (AI)" in cv_text
    assert "biochemistry" not in cv_text.lower()


def test_profile_sync_compact_prompt_and_truncated_json_fallback(tmp_path: Path):
    from services.job_agent.profile_sync import _build_profile_messages, sync_profile_from_discord

    huge_old = {
        "profile_version": 2,
        "candidate_summary": "Data Scientist.",
        "skills": ["Python", "SQL"],
        "projects": [
            {
                "name": "Media Recommendation System",
                "links": ["https://stale-hallucinated.streamlit.app"],
            }
        ],
        "claims": [
            {"id": f"c_{i}", "category": "project", "text": "BLOAT_CLAIM_MARKER " + ("x" * 300)}
            for i in range(40)
        ],
    }
    msgs = _build_profile_messages(
        huge_old,
        "R" * 12000,
        "G" * 5000,
        "P" * 5000,
        parsed_cv={"experience": [{"role": "Analyst"}], "education": [{"degree": "MSc"}]},
    )
    total_prompt_chars = sum(len(m["content"]) for m in msgs)
    assert total_prompt_chars < 15000
    assert "BLOAT_CLAIM_MARKER" not in msgs[1]["content"]
    assert "experience, education" in msgs[0]["content"]

    sample_cv = (
        "JANE DOE\njane@example.com\n\n"
        "SKILLS\nLanguages & Libraries: Python, FastAPI\n\n"
        "PROJECTS\n"
        "Media Recommendation System\n"
        "Stack: Python, FastAPI\n"
        "- Built two-stage neural retrieval pipeline.\n\n"
        "EDUCATION\n"
        "Open Tech University | Master of Information Technology (AI)\n"
        "In View\n"
    )
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(huge_old), encoding="utf-8")

    def dc_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/messages" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "m_trunc_1",
                        "content": "!profile https://github.com/janedoe",
                        "attachments": [
                            {"filename": "cv.txt", "url": "https://cdn.discordapp.com/1/cv.txt", "size": len(sample_cv)}
                        ],
                    }
                ],
            )
        if url.startswith("https://cdn.discordapp.com/"):
            return httpx.Response(200, text=sample_cv)
        if url.startswith("https://api.github.com/users/janedoe/repos"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "media-recommender",
                        "description": "Two-stage neural recommender",
                        "language": "Python",
                        "topics": ["fastapi"],
                        "stargazers_count": 3,
                        "fork": False,
                        "html_url": "https://github.com/janedoe/media-recommender",
                    }
                ],
            )
        return httpx.Response(404)

    def truncated_llm(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{\n"location": "Lagos, ...leep Apnea: 0.90, None:'}}]},
        )

    async def _run():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(dc_handler)) as http,
            PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(truncated_llm)) as llm,
        ):
            return await sync_profile_from_discord(
                profile_path=str(profile_path),
                llm_client=llm,
                http_client=http,
                env={"DISCORD_BOT_TOKEN": "tok", "DISCORD_CHAT_CHANNEL_ID": "c1"},
                post_summary=False,
            )

    res = asyncio.run(_run())
    assert res["updated"] is True
    assert res["profile_version"] == 3
    saved = json.loads(profile_path.read_text(encoding="utf-8"))
    by_name = {p["name"]: p for p in saved["projects"]}
    assert by_name["Media Recommendation System"]["links"] == []
    assert by_name["media-recommender"]["links"] == ["https://github.com/janedoe/media-recommender"]
    assert any(c["category"] == "education" and "Master of Information Technology (AI)" in c["text"] for c in saved["claims"])


def test_cover_letter_and_summary_enforce_candidate_language_on_german_jd():
    from services.job_agent.agents.tailor_agent import (
        generate_cover_letter_with_grounding,
        generate_tailored_summary_with_grounding,
    )
    from services.job_agent.schemas import CoverLetterDraft, TailoredSummaryDraft

    profile = {
        "name": "Jane Doe",
        "skills": ["Python", "FastAPI", "PyTorch"],
        "education": [{"degree": "Master of Information Technology (AI)", "institution": "Open Tech University"}],
        "experience": [{"role": "RMS Analyst", "company": "GridWatch", "highlights": ["Built Python automation systems."]}],
        "projects": [{"name": "Media Recommender", "stack": "Python, FastAPI", "summary": "Two-stage retrieval API."}],
        "claims": [
            {"id": "work_grid_01", "category": "experience", "text": "Built Python automation systems at GridWatch."},
            {"id": "edu_mtu_01", "category": "education", "text": "Master of Information Technology (AI) at Open Tech University."},
        ],
    }
    german_job = {
        "company": "Tim&Co",
        "title": "AI Engineer / Full-Stack Developer (m/w/d)",
        "description": "Wir suchen einen AI Engineer mit Erfahrung in Python, FastAPI und moderner Webentwicklung.",
    }

    cl_attempts = 0
    sum_attempts = 0
    seen_prompts: list[str] = []

    def retry_llm_handler(req: httpx.Request) -> httpx.Response:
        nonlocal cl_attempts, sum_attempts
        body = json.loads(req.content.decode("utf-8"))
        sys_prompt = body["messages"][0]["content"]
        seen_prompts.append(sys_prompt)
        if "CoverLetterDraft" in sys_prompt:
            cl_attempts += 1
            draft = CoverLetterDraft(
                greeting="Dear Hiring Team,",
                paragraphs=[
                    (
                        "Ich bin sehr begeistert von der Gelegenheit, als AI Engineer bei Tim & Co zu arbeiten."
                        if cl_attempts == 1
                        else "I am excited to apply for the AI Engineer role at Tim&Co with my Master of Information Technology (AI)."
                    ),
                    (
                        "Meine praktische Erfahrung umfasst die Entwicklung von Backendsystemen und KI-gestützten Lösungen."
                        if cl_attempts == 1
                        else "At GridWatch, I built Python automation systems and deployed FastAPI services."
                    ),
                ],
                closing="Sincerely,",
                source_claim_ids=["work_grid_01", "edu_mtu_01"],
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": draft.model_dump_json()}}]})
        sum_attempts += 1
        sd = TailoredSummaryDraft(
            tailored_summary=(
                "KI-Ingenieur mit Erfahrung für meine Bewerbung und praktische Kenntnisse."
                if sum_attempts == 1
                else "AI Engineer pursuing Master of Information Technology (AI) with Python and FastAPI delivery."
            ),
            source_claim_ids=["work_grid_01", "edu_mtu_01"],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": sd.model_dump_json()}}]})

    def always_german_handler(_: httpx.Request) -> httpx.Response:
        draft = CoverLetterDraft(
            greeting="Sehr geehrte Damen und Herren,",
            paragraphs=[
                "Ich bin sehr begeistert von der Gelegenheit und freue mich auf Ihre Rückmeldung.",
                "Meine Erfahrungen und Kenntnisse für diese Position sind sehr stark.",
            ],
            closing="Mit freundlichen Grüßen,",
            source_claim_ids=["work_grid_01"],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": draft.model_dump_json()}}]})

    async def _run():
        async with (
            PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(retry_llm_handler)) as llm1,
            PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(always_german_handler)) as llm2,
        ):
            cl_en = await generate_cover_letter_with_grounding(german_job, profile, llm_client=llm1)
            sm_en = await generate_tailored_summary_with_grounding(german_job, profile, llm_client=llm1)
            cl_fb = await generate_cover_letter_with_grounding(german_job, profile, llm_client=llm2)
            de_profile = {**profile, "language": "German"}
            cl_de = await generate_cover_letter_with_grounding(german_job, de_profile, llm_client=llm2)
            return cl_en, sm_en, cl_fb, cl_de

    cl_en, sm_en, cl_fb, cl_de = asyncio.run(_run())
    assert cl_attempts == 2
    assert sum_attempts == 2
    assert any("strictly in English" in p for p in seen_prompts)
    assert "I am excited to apply" in " ".join(cl_en["paragraphs"])
    assert "AI Engineer pursuing Master of Information Technology (AI)" in sm_en
    assert cl_fb["grounding_failed"] is True
    assert "I am writing to express my interest" in " ".join(cl_fb["paragraphs"])
    assert cl_de["grounding_failed"] is False
    assert "Ich bin sehr begeistert" in " ".join(cl_de["paragraphs"])


def test_cover_letter_and_summary_reject_unverified_swe_degree_tense_and_location():
    from services.job_agent.agents.tailor_agent import (
        _check_unverified_claims,
        _filter_profile_for_jd,
        generate_cover_letter_with_grounding,
        generate_tailored_summary_with_grounding,
    )
    from services.job_agent.schemas import CoverLetterDraft, TailoredSummaryDraft

    profile = {
        "name": "Jane Doe",
        "display_location": "UTC+1 (UK/EU overlap)",
        "candidate_summary": "Data Scientist with a background in biochemistry.",
        "skills": ["Python", "FastAPI", "Git"],
        "education": [
            {
                "degree": "Master of Information Technology (Specialisation in AI)",
                "institution": "Open Tech University",
                "status": "In View",
            }
        ],
        "experience": [
            {
                "role": "RMS System Analyst",
                "company": "GridWatch",
                "highlights": ["Built Python automation systems."],
            }
        ],
        "projects": [{"name": "Media Recommender", "stack": "Python, FastAPI", "summary": "Two-stage retrieval API."}],
        "claims": [
            {"id": "work_grid_01", "category": "experience", "text": "Built Python automation systems at GridWatch."},
            {"id": "edu_mtu_01", "category": "education", "text": "Master of Information Technology (Specialisation in AI) at Open Tech University."},
        ],
    }
    tim_job = {
        "company": "Tim&Co",
        "title": "AI Engineer / Full-Stack Developer (m/w/d)",
        "location": "Germany (Remote)",
        "description": "Cloud-based SaaS platform using Python and FastAPI.",
    }

    ctx, _ = _filter_profile_for_jd(tim_job, profile)
    assert ctx["candidate_roles"] == ["RMS System Analyst"]
    assert ctx["display_location"] == "UTC+1 (UK/EU overlap)"

    bad_text = (
        "As someone with a Master of Information Technology (Specialisation in AI), I am applying for the AI Engineer / Full-Stack Developer role. "
        "My background in AI and software engineering aligns with your SaaS platform. "
        "I am prepared to work remotely within Germany."
    )
    v_types = {v["type"] for v in _check_unverified_claims(bad_text, tim_job, profile)}
    assert v_types == {"unverified_discipline", "in_progress_degree", "unverified_location"}

    ok_text = "I am excited to apply for the AI Engineer / Full-Stack Developer role while pursuing a Master of Information Technology (AI) from UTC+1."
    assert _check_unverified_claims(ok_text, tim_job, profile) == []
    swe_profile = {**profile, "experience": [{"role": "Software Engineer", "company": "Acme"}]}
    assert all(v["type"] != "unverified_discipline" for v in _check_unverified_claims(bad_text, tim_job, swe_profile))

    cl_attempts = 0
    sum_attempts = 0
    retry_feedbacks: list[str] = []

    def llm_handler(req: httpx.Request) -> httpx.Response:
        nonlocal cl_attempts, sum_attempts
        body = json.loads(req.content.decode("utf-8"))
        sys_prompt = body["messages"][0]["content"]
        user_prompt = body["messages"][1]["content"]
        if "PREVIOUS" in user_prompt:
            retry_feedbacks.append(user_prompt)
        if "CoverLetterDraft" in sys_prompt:
            cl_attempts += 1
            draft = CoverLetterDraft(
                greeting="Dear Hiring Team,",
                paragraphs=[
                    (
                        "As someone with a Master of Information Technology (Specialisation in AI), my background in AI and software engineering aligns with Tim&Co."
                        if cl_attempts == 1
                        else "Currently pursuing a Master of Information Technology (Specialisation in AI) alongside my role as RMS System Analyst, I bring applied AI and Python experience to Tim&Co."
                    ),
                    (
                        "I am prepared to work remotely within Germany."
                        if cl_attempts == 1
                        else "Operating remotely from UTC+1 (UK/EU overlap), I look forward to contributing to your team."
                    ),
                ],
                closing="Sincerely,",
                source_claim_ids=["work_grid_01", "edu_mtu_01"],
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": draft.model_dump_json()}}]})
        sum_attempts += 1
        sd = TailoredSummaryDraft(
            tailored_summary=(
                "AI specialist with a background in software engineering and with a Master of Information Technology."
                if sum_attempts == 1
                else "RMS System Analyst pursuing Master of Information Technology (Specialisation in AI) with Python and FastAPI experience."
            ),
            source_claim_ids=["work_grid_01", "edu_mtu_01"],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": sd.model_dump_json()}}]})

    async def _run():
        async with PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(llm_handler)) as llm:
            cl = await generate_cover_letter_with_grounding(tim_job, profile, llm_client=llm)
            sm = await generate_tailored_summary_with_grounding(tim_job, profile, llm_client=llm)
            return cl, sm

    cl_res, sm_res = asyncio.run(_run())
    assert cl_attempts == 2
    assert sum_attempts == 2
    assert cl_res["grounding_failed"] is False
    joined_cl = " ".join(cl_res["paragraphs"])
    assert "software engineering" not in joined_cl.lower()
    assert "within Germany" not in joined_cl
    assert "Currently pursuing" in joined_cl
    assert "software engineering" not in sm_res.lower()
    assert "pursuing Master of Information Technology" in sm_res
    assert len(retry_feedbacks) == 2


def test_fintech_domestic_job_filters_biochem_protein_junk_and_timezone(tmp_path: Path):
    import io
    from pypdf import PdfReader
    from services.job_agent.agents.tailor_agent import (
        _filter_profile_for_jd,
        _is_bio_jd,
        _is_local_domestic_job,
        fallback_cover_letter,
        generate_cover_letter_with_grounding,
        validate_cached_summary,
    )
    from services.job_agent.cv_pdf import generate_cover_letter_pdf, generate_tailored_cv_pdf
    from services.job_agent.db import get_job_full, init_db, save_evaluations_and_drafts, upsert_jobs
    from services.job_agent.discord_bot.chat_assistant import execute_slash_command
    from services.job_agent.profile_sync import sync_profile_from_discord
    from services.job_agent.schemas import CoverLetterDraft, NormalizedJob, TailoredSummaryDraft

    fin_job = {
        "job_id": 420,
        "company": "FinPay",
        "title": "Data Analyst - Credit",
        "location": "Toronto, Canada",
        "description": (
            "FinPay builds modern credit and payment tools. Support credit product lifecycle, "
            "portfolio performance metrics, A/B tests, SQL data extraction, Python statistical analysis, "
            "and analytical reports or dashboards. "
            "Benefits Why join FinPay? Group life insurance, Medical insurance, Employee wellness app."
        ),
    }
    bio_job = {
        "company": "BioGen",
        "title": "Bioinformatics Data Scientist",
        "description": "Analyze clinical patient outcomes, proteomics, and protein embeddings.",
    }
    assert _is_bio_jd(fin_job) is False
    assert _is_bio_jd(bio_job) is True

    profile = {
        "name": "Jane Doe",
        "location": "UTC-5 (EST overlap)",
        "work_authorization": {"citizenship": "Canada"},
        "candidate_summary": "Data and ML Scientist with a background in biochemistry building AI systems.",
        "skills": ["Python", "SQL", "Power BI", "Biochemistry", "Healthcare Analytics", "Fintech Data Patterns"],
        "skill_groups": {
            "Languages & Libraries": ["Python", "SQL", "Scikit-learn"],
            "Data & BI Tools": ["Power BI", "Excel"],
            "Domain Knowledge": ["Healthcare Analytics", "Biomedical Data", "Biochemistry", "Fintech Data Patterns"],
        },
        "education": [
            {"degree": "Master of Information Technology (Specialisation in AI)", "institution": "Open Tech University", "status": "In View"},
            {"degree": "BSc Biochemistry", "institution": "State University", "status": "Completed"},
        ],
        "experience": [
            {
                "role": "Remote Monitoring System (RMS) Analyst",
                "company": "GridWatch",
                "period": "Jun 2024 - Present",
                "highlights": [
                    "Built an automation system that captures and classifies faults with 85% efficiency, reducing detection time by 80%.",
                ],
            },
            {
                "role": "Data Analyst Intern",
                "company": "MetricLab",
                "period": "Jan 2023 - Jun 2023",
                "highlights": [
                    "Developed analytical solutions using SQL and Power BI to solve business problems and present KPIs to stakeholders.",
                ],
            },
        ],
        "projects": [
            {
                "name": "Media Recommendation System",
                "stack": "Python, FastAPI, PostgreSQL",
                "summary": "Two-stage neural retrieval pipeline with FastAPI and PostgreSQL.",
                "links": ["https://github.com/janedoe/media-recommender"],
            },
            {
                "name": "protein-vector-eval",
                "stack": "Python",
                "summary": "Evaluates compression of ESM-2 protein embeddings using SCOPe dataset.",
                "links": ["https://github.com/janedoe/protein-vector-eval"],
            },
            {
                "name": "Analyzing Hotel Guest Experience",
                "stack": "Power BI",
                "summary": "Analyzed guest trends and KPIs for operational decision-making.",
                "links": ["https://github.com/janedoe/hotel-analysis"],
            },
            {
                "name": "janedoe.github.io",
                "stack": "HTML",
                "summary": "Portfolio website",
                "links": ["https://github.com/janedoe/janedoe.github.io"],
            },
            {
                "name": "skills-github-pages",
                "stack": "",
                "summary": "My clone repository",
                "links": ["https://github.com/janedoe/skills-github-pages"],
            },
        ],
        "claims": [
            {"id": "proj_protein_01", "category": "project", "text": "Evaluates ESM-2 protein embeddings on SCOPe dataset."},
            {"id": "work_grid_01", "category": "work_experience", "text": "Built an automation system that captures and classifies faults with 85% efficiency, reducing detection time by 80%."},
            {"id": "work_met_01", "category": "work_experience", "text": "Developed analytical solutions using SQL and Power BI to solve business problems and present KPIs to stakeholders."},
            {"id": "edu_mtu_01", "category": "education", "text": "Master of Information Technology (Specialisation in AI) | Open Tech University | In View"},
        ],
    }

    assert _is_local_domestic_job(fin_job, profile) is True
    ctx, filtered_claims = _filter_profile_for_jd(fin_job, profile)
    assert ctx.get("same_country_role") is True
    assert "UTC-5" not in str(ctx.get("display_location") or "")
    assert "candidate_summary" not in ctx
    assert "Biochemistry" not in ctx["skills"]
    proj_names = [p["name"] for p in ctx["projects"]]
    assert "protein-vector-eval" not in proj_names
    assert "janedoe.github.io" not in proj_names
    assert "skills-github-pages" not in proj_names
    assert "Analyzing Hotel Guest Experience" in proj_names
    assert all("protein" not in c["text"].lower() and "biochem" not in c["text"].lower() for c in filtered_claims)

    stale_bio_summary = "Experienced Data Scientist with a strong background in biochemistry."
    assert validate_cached_summary(stale_bio_summary, fin_job, profile) is False
    stale_tz_summary = "Data Analyst operating in UTC-5 with Python and SQL."
    assert validate_cached_summary(stale_tz_summary, fin_job, profile) is False

    cv_bytes = generate_tailored_cv_pdf(fin_job, profile)
    cv_text = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(cv_bytes)).pages)
    assert "UTC-5" not in cv_text
    assert "protein-vector-eval" not in cv_text
    assert "janedoe.github.io" not in cv_text
    assert "Analyzing Hotel Guest Experience" in cv_text
    assert "Fintech Data Patterns" in cv_text
    assert "Healthcare Analytics" not in cv_text
    assert "Biomedical Data" not in cv_text

    fb_cl = fallback_cover_letter(fin_job, profile)
    fb_joined = " ".join(fb_cl["paragraphs"])
    assert "UTC-5" not in fb_joined
    assert "biochemistry" not in fb_joined.lower()

    cl_attempts = 0
    seen_user_prompts: list[str] = []

    def llm_cl_handler(req: httpx.Request) -> httpx.Response:
        nonlocal cl_attempts
        body = json.loads(req.content.decode("utf-8"))
        sys_p = body["messages"][0]["content"]
        usr_p = body["messages"][1]["content"]
        seen_user_prompts.append(usr_p)
        if "CoverLetterDraft" in sys_p:
            cl_attempts += 1
            if cl_attempts == 1:
                draft = CoverLetterDraft(
                    greeting="Dear Hiring Manager,",
                    paragraphs=[
                        "As someone with a background in biochemistry, I am excited about FinPay.",
                        "I am prepared to work in the UTC-5 timezone.",
                    ],
                    closing="Sincerely,",
                    source_claim_ids=["work_grid_01"],
                )
            else:
                draft = CoverLetterDraft(
                    greeting="Dear Hiring Manager,",
                    paragraphs=[
                        "At GridWatch and MetricLab, I built SQL and Power BI KPI reporting and automated Python fault analytics aligned with FinPay's mission.",
                        "I built an automation system with 85% efficiency, reducing detection time by 80%, and delivered SQL and Power BI solutions for stakeholders.",
                        "I look forward to contributing to FinPay's Credit team.",
                    ],
                    closing="Sincerely,",
                    source_claim_ids=["work_grid_01", "work_met_01"],
                )
            return httpx.Response(200, json={"choices": [{"message": {"content": draft.model_dump_json()}}]})
        sd = TailoredSummaryDraft(
            tailored_summary="Data Analyst with SQL, Power BI, and Python automation experience reducing detection time by 80%.",
            source_claim_ids=["work_grid_01", "work_met_01"],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": sd.model_dump_json()}}]})

    async def _run_cl():
        async with PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(llm_cl_handler)) as llm:
            return await generate_cover_letter_with_grounding(
                fin_job,
                profile,
                llm_client=llm,
                user_instructions="Incorporate FinPay's values and highlight SQL + Power BI.",
            )

    cl_res = asyncio.run(_run_cl())
    assert cl_attempts == 2
    assert cl_res["grounding_failed"] is False
    assert any("Incorporate FinPay's values" in p for p in seen_user_prompts)
    cl_pdf_text = "\n".join(
        p.extract_text() or "" for p in PdfReader(io.BytesIO(generate_cover_letter_pdf(fin_job, profile, cl_res))).pages
    )
    assert "UTC-5" not in cl_pdf_text
    assert "biochemistry" not in cl_pdf_text.lower()

    db_path = str(tmp_path / "fin_ask.db")
    init_db(db_path)
    upsert_jobs(
        [
            NormalizedJob(
                source="workable",
                external_id="fin-1",
                url="https://apply.workable.com/j/FIN123",
                company="FinPay",
                title="Data Analyst - Credit",
                location="Toronto, Canada",
                is_remote=False,
                description=fin_job["description"],
            )
        ],
        db_path=db_path,
    )
    with sqlite3.connect(db_path) as conn:
        jid = int(conn.execute("SELECT id FROM jobs").fetchone()[0])
    save_evaluations_and_drafts(
        db_path,
        [
            {
                "job_id": jid,
                "trust_score": 85,
                "trust_category": "legit",
                "fit_score": 75,
                "auth_tag": "keep_remote",
                "route": ROUTE_PATH_A,
                "safe_comp_label": "Undisclosed",
                "draft": {
                    "bullets": [],
                    "outreach_message": "",
                    "linkedin_search_query": '"Data Analyst" "FinPay"',
                    "tailored_summary": stale_bio_summary,
                },
            }
        ],
    )
    prof_path = tmp_path / "profile.json"
    prof_path.write_text(json.dumps(profile), encoding="utf-8")
    cl_attempts = 0
    seen_user_prompts.clear()

    def dc_handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": "ok"})

    async def _run_ask():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(dc_handler)) as dc,
            PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(llm_cl_handler)) as llm,
        ):
            return await execute_slash_command(
                "ask",
                {
                    "question": "I need a CV and cover letter for #1 showing my strongest SQL feats and FinPay's values",
                    "job_id": jid,
                    "attach_cv": True,
                    "attach_cover_letter": True,
                },
                "c1",
                "tok-fin",
                db_path=db_path,
                profile_path=prof_path,
                llm_client=llm,
                discord_client=dc,
                env={"DISCORD_APPLICATION_ID": "app-1", "DISCORD_BOT_TOKEN": "tok-1"},
            )

    ask_res = asyncio.run(_run_ask())
    assert ask_res["attached_cv"] is True
    assert ask_res["attached_cover_letter"] is True
    updated = get_job_full(db_path, jid)
    assert updated is not None and "biochemistry" not in updated["draft"]["tailored_summary"].lower()
    assert any("strongest SQL feats and FinPay's values" in p for p in seen_user_prompts)

    def sync_dc(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/messages" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "m_junk_1",
                        "content": "!profile https://github.com/janedoe",
                        "attachments": [
                            {"filename": "cv.txt", "url": "https://cdn.discordapp.com/1/cv.txt", "size": 50}
                        ],
                    }
                ],
            )
        if url.startswith("https://cdn.discordapp.com/"):
            return httpx.Response(200, text="JANE DOE\nToronto, Canada | jane@example.com\nSKILLS\nPython, SQL\n")
        if url.startswith("https://api.github.com/users/janedoe/repos"):
            return httpx.Response(
                200,
                json=[
                    {"name": "janedoe.github.io", "description": "Portfolio website", "language": "HTML", "topics": [], "stargazers_count": 0, "fork": False, "html_url": "https://github.com/janedoe/janedoe.github.io"},
                    {"name": "skills-github-pages", "description": "My clone repository", "language": "", "topics": [], "stargazers_count": 0, "fork": False, "html_url": "https://github.com/janedoe/skills-github-pages"},
                    {"name": "media-recommender", "description": "Two-stage neural recommender", "language": "Python", "topics": ["fastapi"], "stargazers_count": 3, "fork": False, "html_url": "https://github.com/janedoe/media-recommender"},
                ],
            )
        return httpx.Response(404)

    async def _run_sync():
        sync_prof_path = tmp_path / "sync_profile.json"
        sync_prof_path.write_text(json.dumps({"profile_version": 1, "skills": ["Python"]}), encoding="utf-8")
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(sync_dc)) as dc,
            PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(lambda _: httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}]}))) as llm,
        ):
            await sync_profile_from_discord(
                profile_path=str(sync_prof_path),
                llm_client=llm,
                http_client=dc,
                env={"DISCORD_BOT_TOKEN": "tok", "DISCORD_CHAT_CHANNEL_ID": "c1"},
                post_summary=False,
            )
        return json.loads(sync_prof_path.read_text(encoding="utf-8"))

    synced = asyncio.run(_run_sync())
    assert synced["local_location"] == "Toronto, Canada"
    synced_names = {p["name"] for p in synced["projects"]}
    assert "media-recommender" in synced_names
    assert "janedoe.github.io" not in synced_names
    assert "skills-github-pages" not in synced_names


def test_profile_sync_preserves_skills_and_blocks_cross_project_contamination(tmp_path: Path):
    from services.job_agent.profile_sync import fetch_portfolio_text, sync_profile_from_discord
    from services.job_agent.schemas import ProfileClaim, ProfileProject, ProfileUpdateDraft

    sample_cv = (
        "JANE DOE\nToronto, Canada | jane@example.com\n\n"
        "TECHNICAL SKILLS\n"
        "Languages & Libraries: Python, SQL, Scikit-learn\n"
        "ML & AI: NLP, RAG\n"
        "MLOps & Deployment: FastAPI, Docker\n\n"
        "PROJECTS\n"
        "Media Recommendation System (In Progress)\n"
        "Stack: Python, FastAPI\n"
        "- Built a two-stage neural retrieval pipeline using MiniLM embeddings.\n"
    )
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(
        json.dumps(
            {
                "profile_version": 3,
                "skills": ["Python", "SQL", "PyTorch", "XGBoost", "vLLM", "Modal"],
                "skill_groups": {
                    "ML & AI": ["NLP", "PyTorch", "XGBoost"],
                    "MLOps & Deployment": ["FastAPI", "vLLM", "Modal"],
                },
                "projects": [
                    {
                        "name": "Internal Analytics Engine (Private Repo)",
                        "summary": "75-item labeled benchmark: 100% precision (10/10), 0.79 Spearman rho, 3.66 s per item.",
                        "links": [],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    portfolio_html = (
        "<html><body>"
        "<article><h3>Media Recommender</h3><p>Two-stage neural retrieval.</p></article>"
        "<article><h3>Open Analytics</h3><p>On a 75-item labeled benchmark: 100% precision (10/10), 0.79 Spearman rho.</p>"
        "<a href='https://github.com/janedoe/open-analytics'>Repo</a></article>"
        "</body></html>"
    )

    def dc_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "/messages" in url:
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "m_hygiene_1",
                        "content": "!profile https://github.com/janedoe https://janedoe.example.dev/",
                        "attachments": [
                            {"filename": "cv.txt", "url": "https://cdn.discordapp.com/1/cv.txt", "size": len(sample_cv)}
                        ],
                    }
                ],
            )
        if url.startswith("https://cdn.discordapp.com/"):
            return httpx.Response(200, text=sample_cv)
        if url.startswith("https://janedoe.example.dev/"):
            return httpx.Response(200, text=portfolio_html)
        if url.startswith("https://api.github.com/users/janedoe/repos"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "media-recommender",
                        "description": "Two-stage neural recommender",
                        "language": "Python",
                        "topics": ["fastapi"],
                        "stargazers_count": 3,
                        "fork": False,
                        "html_url": "https://github.com/janedoe/media-recommender",
                    },
                    {
                        "name": "open-analytics",
                        "description": "Analytics benchmark tool",
                        "language": "Python",
                        "topics": ["analytics"],
                        "stargazers_count": 5,
                        "fork": False,
                        "html_url": "https://github.com/janedoe/open-analytics",
                    },
                ],
            )
        return httpx.Response(404)

    def sync_llm(_: httpx.Request) -> httpx.Response:
        draft = ProfileUpdateDraft(
            name="Jane Doe",
            candidate_summary="ML Engineer.",
            skills=["Python", "SQL"],
            projects=[
                ProfileProject(
                    name="Media Recommendation System (In Progress)",
                    links=[
                        "https://github.com/janedoe/media-recommender",
                        "https://github.com/janedoe/open-analytics",
                    ],
                )
            ],
            claims=[
                ProfileClaim(
                    id="proj_media_rec_sys_01",
                    category="projects",
                    text="On a 75-item labeled benchmark: 100% precision (10/10), 0.79 Spearman rho, at 3.66 s per item.",
                )
            ],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": draft.model_dump_json()}}]})

    async def _run():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(dc_handler)) as http,
            PrivateLLMClient(base_url="https://llm.local", api_key="k", transport=httpx.MockTransport(sync_llm)) as llm,
        ):
            port_txt = await fetch_portfolio_text("https://janedoe.example.dev/", http)
            res = await sync_profile_from_discord(
                profile_path=str(profile_path),
                llm_client=llm,
                http_client=http,
                env={"DISCORD_BOT_TOKEN": "tok", "DISCORD_CHAT_CHANNEL_ID": "c1"},
                post_summary=False,
            )
            return port_txt, res

    port_txt, _ = asyncio.run(_run())
    assert "Media Recommender\nTwo-stage neural retrieval." in port_txt
    saved = json.loads(profile_path.read_text(encoding="utf-8"))

    for expected in ("PyTorch", "XGBoost", "vLLM", "Modal"):
        assert expected in saved["skills"]
    assert "PyTorch" in saved["skill_groups"]["ML & AI"]
    assert "XGBoost" in saved["skill_groups"]["ML & AI"]
    assert "vLLM" in saved["skill_groups"]["MLOps & Deployment"]
    assert "Modal" in saved["skill_groups"]["MLOps & Deployment"]

    by_name = {p["name"]: p for p in saved["projects"]}
    assert by_name["Media Recommendation System (In Progress)"]["links"] == ["https://github.com/janedoe/media-recommender"]
    assert "open-analytics" in by_name
    assert by_name["open-analytics"]["links"] == ["https://github.com/janedoe/open-analytics"]

    claim_ids = {c["id"]: c["text"] for c in saved["claims"]}
    assert "proj_media_rec_sys_01" not in claim_ids
    assert any("75-item labeled benchmark" in t for t in claim_ids.values())
