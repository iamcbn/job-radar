from __future__ import annotations

import asyncio
import io
import json
import sqlite3
import sys
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from nacl.signing import SigningKey

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.job_agent.agents.comp_router import ROUTE_PATH_A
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
from services.job_agent.cv_pdf import _PdfCanvas, generate_tailored_cv_pdf
from services.job_agent.db import init_db, save_evaluations_and_drafts, upsert_jobs
from services.job_agent.discord_bot.chat_assistant import execute_slash_command
from services.job_agent.discord_bot.webhook import create_webhook_app
from services.job_agent.schemas import CoverLetterDraft, NormalizedJob, TailoredSummaryDraft
from services.private_llm.client import PrivateLLMClient


def _sign(signing_key: SigningKey, timestamp: str, body: bytes) -> dict[str, str]:
    sig = signing_key.sign(timestamp.encode("utf-8") + body).signature.hex()
    return {"X-Signature-Ed25519": sig, "X-Signature-Timestamp": timestamp}


def _seed_job(db_path: str, external_id: str = "docx-1", company: str = "PostHog") -> int:
    init_db(db_path)
    now = datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc)
    upsert_jobs(
        [
            NormalizedJob(
                source="greenhouse",
                external_id=external_id,
                url=f"https://example.com/{external_id}",
                company=company,
                title="IoT Data Scientist",
                location="Remote - Worldwide",
                is_remote=True,
                description="Build telemetry anomaly detection pipelines with Python and SQL.",
                raw_salary_text="$30,000/yr",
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
                "fit_score": 88,
                "auth_tag": "keep_remote",
                "route": ROUTE_PATH_A,
                "safe_comp_label": "Est. Comp above target",
                "path_b_signals": [],
                "missing_skills": ["Kubernetes"],
                "rationale": "Strong telemetry and Python alignment.",
                "disclosed_salary_text": "$30,000/yr",
                "profile_version": 1,
                "draft": {
                    "bullets": [
                        {
                            "text": "Monitored IoT telemetry across 120 field sites over 2.5 years.",
                            "source_claim_ids": ["work_telemetry_01"],
                        }
                    ],
                    "outreach_message": "Hi team, I reduced alarm triage overhead across 120 sites.",
                    "linkedin_search_query": f'"Head of Data" "{company}"',
                },
            }
        ],
        now=now,
    )
    return job_id


def _inspect_docx(docx_bytes: bytes) -> tuple[str, str]:
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
        names = set(zf.namelist())
        assert {
            "[Content_Types].xml",
            "_rels/.rels",
            "word/_rels/document.xml.rels",
            "word/styles.xml",
            "word/document.xml",
        }.issubset(names)
        for xml_name in names:
            ET.fromstring(zf.read(xml_name).decode("utf-8"))
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        rels_xml = zf.read("word/_rels/document.xml.rels").decode("utf-8")
    return doc_xml, rels_xml


def test_tailored_cv_and_cover_letter_docx_valid_ooxml():
    profile = json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))
    profile["name"] = "Ada & Candidate <Test>\x00"
    profile["email"] = "ada@example.com"
    profile["links"] = {"github": "https://github.com/adacand", "linkedin": "https://linkedin.com/in/adacand"}
    job_rec = {
        "job_id": 42,
        "title": "IoT Data Scientist",
        "company": "SensorCo & Labs",
        "description": "Python telemetry pipelines",
        "route": ROUTE_PATH_A,
        "draft": {
            "tailored_summary": "Data scientist building telemetry & ML pipelines <v2>.",
            "bullets": [{"text": "Reduced alarm triage overhead by 30%."}],
        },
    }

    cv_bytes = generate_tailored_cv_docx(job_rec, profile)
    cv_doc, cv_rels = _inspect_docx(cv_bytes)
    assert "Ada &lt;Test&gt;" in cv_doc
    assert "SensorCo &amp; Labs" in cv_doc
    assert "Data scientist building telemetry &amp; ML pipelines &lt;v2&gt;." in cv_doc
    assert "https://github.com/adacand" in cv_rels
    assert "mailto:ada@example.com" in cv_rels
    assert build_tailored_cv_docx_filename("SensorCo", "IoT Data Scientist", 42, candidate_name="Ada Candidate").endswith(".docx")

    cl_bytes = generate_cover_letter_docx(
        job_rec,
        profile,
        {"greeting": "Dear SensorCo Team,", "paragraphs": ["Telemetry & ML paragraph."], "closing": "Sincerely,"},
    )
    cl_doc, _ = _inspect_docx(cl_bytes)
    assert "Dear SensorCo Team," in cl_doc
    assert "Telemetry &amp; ML paragraph." in cl_doc
    assert build_cover_letter_docx_filename("SensorCo", "IoT Data Scientist", 42, candidate_name="Ada Candidate").endswith(".docx")


def test_convert_pdf_bytes_to_docx_and_render_text_to_docx():
    profile = json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))
    profile["name"] = "Ada Candidate"
    profile["links"] = {"github": "https://github.com/adacand"}
    job_rec = {
        "job_id": 7,
        "title": "Data Engineer",
        "company": "Acme Corp",
        "description": "SQL and Python ETL",
        "route": ROUTE_PATH_A,
        "draft": {"tailored_summary": "Built reliable ETL pipelines.", "bullets": []},
    }
    pdf_bytes = generate_tailored_cv_pdf(job_rec, profile)
    docx_bytes, meta = convert_pdf_bytes_to_docx(pdf_bytes)
    doc_xml, rels_xml = _inspect_docx(docx_bytes)
    assert meta["page_count"] >= 1
    assert meta["char_count"] > 50
    assert "Ada Candidate" in doc_xml
    assert "https://github.com/adacand" in rels_xml

    blank_pdf = _PdfCanvas().to_bytes()
    with pytest.raises(ValueError, match="empty or image-only"):
        convert_pdf_bytes_to_docx(blank_pdf)

    md_docx = render_text_to_docx("# Resume\n\n## Experience\n- Built pipelines & APIs\n- Improved latency")
    md_xml, _ = _inspect_docx(md_docx)
    assert "EXPERIENCE" in md_xml
    assert "Built pipelines &amp; APIs" in md_xml
    assert build_converted_docx_filename("My Resume (Final).PDF") == "My_Resume_Final.docx"


def test_webhook_ask_file_attachment_and_cdn_validation(tmp_path: Path):
    sk = SigningKey.generate()
    pub_hex = sk.verify_key.encode().hex()
    spawned: list[tuple[str, dict[str, Any], str, str]] = []
    client = TestClient(
        create_webhook_app(
            public_key=pub_hex,
            spawn_command=lambda name, opts, chan, tok: spawned.append((name, opts, chan, tok)),
        )
    )
    body = json.dumps(
        {
            "type": 2,
            "channel_id": "chat-1",
            "token": "tok-conv",
            "data": {
                "name": "ask",
                "options": [
                    {"name": "question", "type": 3, "value": "convert this pdf to docx"},
                    {"name": "file", "type": 11, "value": "att-1"},
                ],
                "resolved": {
                    "attachments": {
                        "att-1": {
                            "id": "att-1",
                            "filename": "candidate_cv.pdf",
                            "size": 1024,
                            "url": "https://cdn.discordapp.com/attachments/1/2/candidate_cv.pdf",
                            "content_type": "application/pdf",
                        }
                    }
                },
            },
        }
    ).encode("utf-8")
    resp = client.post("/", content=body, headers=_sign(sk, "1700000300", body))
    assert resp.status_code == 200
    assert resp.json() == {"type": 5}
    assert spawned[0][0] == "ask"
    assert spawned[0][1]["file_attachment"]["filename"] == "candidate_cv.pdf"

    db_path = str(tmp_path / "cdn.db")
    profile_path = tmp_path / "profile.json"
    profile_path.write_text("{}", encoding="utf-8")
    env = {"DISCORD_APPLICATION_ID": "app-1", "DISCORD_BOT_TOKEN": "bot-1"}

    async def _run_bad():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"id": "ok"}))) as dc:
            return await execute_slash_command(
                "ask",
                {
                    "question": "convert to docx",
                    "file_attachment": {
                        "filename": "evil.pdf",
                        "size": 100,
                        "url": "https://evil.example.com/evil.pdf",
                        "content_type": "application/pdf",
                    },
                },
                "chat-1",
                "tok-bad",
                db_path=db_path,
                profile_path=profile_path,
                discord_client=dc,
                env=env,
            )

    res_bad = asyncio.run(_run_bad())
    assert res_bad["ok"] is False
    assert "trusted Discord CDN" in res_bad["error"]


def test_ask_docx_tailored_cv_cover_letter_and_pdf_upload(tmp_path: Path):
    db_path = str(tmp_path / "ask_docx.db")
    jid = _seed_job(db_path)
    profile = json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))
    profile["name"] = "Ada Candidate"
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(profile), encoding="utf-8")

    sample_pdf = generate_tailored_cv_pdf(
        {"job_id": jid, "title": "IoT Data Scientist", "company": "PostHog", "description": "Python", "route": ROUTE_PATH_A},
        profile,
    )
    dc_calls: list[tuple[str, str, bytes]] = []
    llm_calls: list[dict[str, Any]] = []

    def dc_handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if req.method == "GET" and "cdn.discordapp.com" in url:
            return httpx.Response(200, content=sample_pdf)
        dc_calls.append((req.method, url, req.content))
        return httpx.Response(200, json={"id": "ok"})

    def llm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        llm_calls.append(body)
        if "response_format" in body:
            schema_name = ((body.get("response_format") or {}).get("json_schema") or {}).get("name", "")
            if "cover" in schema_name.lower():
                cl = CoverLetterDraft(
                    greeting="Dear PostHog Team,",
                    paragraphs=["I built telemetry pipelines for 120 sites."],
                    closing="Best regards,",
                    source_claim_ids=["work_telemetry_01"],
                )
                return httpx.Response(200, json={"choices": [{"message": {"content": cl.model_dump_json()}}]})
            sd = TailoredSummaryDraft(
                tailored_summary="IoT Data Scientist experienced in telemetry monitoring.",
                source_claim_ids=["work_telemetry_01"],
            )
            return httpx.Response(200, json={"choices": [{"message": {"content": sd.model_dump_json()}}]})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "# Ada Candidate\n\n## Summary\n- Tightened telemetry summary."}}]},
        )

    env = {"DISCORD_APPLICATION_ID": "app-1", "DISCORD_BOT_TOKEN": "bot-1"}
    pdf_att = {
        "filename": "uploaded_resume.pdf",
        "size": len(sample_pdf),
        "url": "https://cdn.discordapp.com/attachments/1/2/uploaded_resume.pdf",
        "content_type": "application/pdf",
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
            r_cv_docx = await execute_slash_command(
                "ask",
                {"question": f"Send my tailored CV for #{jid} as docx"},
                "chat-1",
                "tok-cv-docx",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                discord_client=dc,
                env=env,
            )
            r_cv_both = await execute_slash_command(
                "ask",
                {"question": f"Send my CV for #{jid} as pdf and docx", "attach_cv": True},
                "chat-1",
                "tok-cv-both",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                discord_client=dc,
                env=env,
            )
            r_cl_docx = await execute_slash_command(
                "ask",
                {"question": f"Write a cover letter for #{jid} as a word document"},
                "chat-1",
                "tok-cl-docx",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                discord_client=dc,
                env=env,
            )
            calls_before_pure_convert = len(llm_calls)
            r_pure_conv = await execute_slash_command(
                "ask",
                {"question": "convert this pdf to docx", "file_attachment": pdf_att},
                "chat-1",
                "tok-pure",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                discord_client=dc,
                env=env,
            )
            calls_after_pure_convert = len(llm_calls)
            r_edit_conv = await execute_slash_command(
                "ask",
                {"question": "tighten the summary and export to docx", "file_attachment": pdf_att},
                "chat-1",
                "tok-edit",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                discord_client=dc,
                env=env,
            )
            return (
                r_cv_docx,
                r_cv_both,
                r_cl_docx,
                calls_before_pure_convert,
                r_pure_conv,
                calls_after_pure_convert,
                r_edit_conv,
            )

    r_cv_docx, r_cv_both, r_cl_docx, before_pure, r_pure_conv, after_pure, r_edit_conv = asyncio.run(_run())

    assert r_cv_docx["attached_cv"] is True and r_cv_docx["attached_docx"] is True and r_cv_docx["attached_pdf"] is False
    assert r_cv_both["attached_cv"] is True and r_cv_both["attached_docx"] is True and r_cv_both["attached_pdf"] is True
    assert r_cl_docx["attached_cover_letter"] is True and r_cl_docx["attached_docx"] is True and r_cl_docx["attached_pdf"] is False
    assert before_pure == after_pure
    assert r_pure_conv["attached_docx"] is True and r_pure_conv["attached_pdf"] is False
    assert r_edit_conv["attached_docx"] is True
    assert b"Ada_Candidate_IoT_Data_Scientist_PostHog.docx" in [b for _, u, b in dc_calls if "tok-cv-docx" in u][0]
    assert DOCX_MIME_TYPE.encode("ascii") in [b for _, u, b in dc_calls if "tok-pure" in u][0]
    assert b"Ada_Candidate_Cover_Letter_IoT_Data_Scientist_PostHog.docx" in [b for _, u, b in dc_calls if "tok-cl-docx" in u][0]
    assert b"uploaded_resume.docx" in [b for _, u, b in dc_calls if "tok-edit" in u][0]


def test_deterministic_english_variant_selection(tmp_path: Path):
    from services.job_agent.agents.tailor_agent import _candidate_language, _check_language_violations

    assert _candidate_language({"location": "UTC+1 (UK/EU overlap)"}) == "British English"
    assert _candidate_language({"work_authorization": {"citizenship": "Nigeria"}}) == "British English"
    assert _candidate_language({"location": "Austin, TX, USA"}) == "American English"
    assert _candidate_language({"location": "Remote"}) == "English"
    assert _candidate_language({"location": "Austin, TX, USA", "language": "British English"}) == "British English"

    violations = _check_language_violations(
        "Sehr geehrte Damen und Herren, ich habe viele Erfahrungen mit dieser Stelle.",
        {"location": "London, UK"},
    )
    assert violations and violations[0]["type"] == "wrong_language"

    db_path = str(tmp_path / "lang.db")
    _seed_job(db_path)
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps({"location": "UTC+1 (UK/EU overlap)"}), encoding="utf-8")
    captured_sys: list[str] = []

    def llm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        captured_sys.append(body["messages"][0]["content"])
        return httpx.Response(200, json={"choices": [{"message": {"content": "Organised telemetry summary."}}]})

    async def _run():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"id": "ok"}))) as dc,
            PrivateLLMClient(base_url="https://private-llm.modal.run", api_key="tok", transport=httpx.MockTransport(llm_handler)) as llm,
        ):
            return await execute_slash_command(
                "ask",
                {"question": "Summarise my fit"},
                "chat-1",
                "tok-lang",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                discord_client=dc,
                env={"DISCORD_APPLICATION_ID": "app-1", "DISCORD_BOT_TOKEN": "bot-1"},
            )

    res = asyncio.run(_run())
    assert res["ok"] is True
    assert "British English" in captured_sys[0]
