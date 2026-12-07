from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.job_agent.agents.outreach_crm import mark_outreach_sent, upsert_outreach_draft
from services.job_agent.cv_pdf import generate_tailored_cv_pdf
from services.job_agent.db import init_db, upsert_jobs
from services.job_agent.mcp_server import (
    JobAgentMCPServer,
    MCPConfig,
    create_mcp_http_app,
)
from services.job_agent.schemas import NormalizedJob


def _make_server(tmp_path: Path) -> JobAgentMCPServer:
    cfg = MCPConfig(
        db_path=str(tmp_path / "data" / "job_agent.db"),
        profile_path=tmp_path / "config" / "profile.json",
        watchlist_path=tmp_path / "config" / "watchlist.json",
        sources_path=tmp_path / "config" / "sources.json",
        path_c_path=tmp_path / "config" / "path_c_programs.json",
        cv_dir=tmp_path / "data" / "cv_exports",
        feedback_path=tmp_path / "data" / "feedback_evals.jsonl",
    )
    return JobAgentMCPServer(cfg)


def test_mcp_protocol_handshake_tools_and_resources(tmp_path: Path):
    srv = _make_server(tmp_path)

    init_resp = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test"}},
            }
        )
    )
    assert init_resp is not None
    assert init_resp["result"]["protocolVersion"] == "2025-03-26"
    assert init_resp["result"]["serverInfo"]["name"] == "job-radar-mcp"
    assert "prompts" in init_resp["result"]["capabilities"]

    notif_resp = asyncio.run(
        srv.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    assert notif_resp is None

    ping_resp = asyncio.run(srv.handle_message({"jsonrpc": "2.0", "id": 2, "method": "ping"}))
    assert ping_resp == {"jsonrpc": "2.0", "id": 2, "result": {}}

    tools_resp = asyncio.run(srv.handle_message({"jsonrpc": "2.0", "id": 3, "method": "tools/list"}))
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert tool_names == {
        "init_workspace",
        "extract_resume_file",
        "save_profile",
        "manage_watchlist",
        "configure_sources",
        "source_jobs",
        "prerank_jobs",
        "search_jobs",
        "get_job_details",
        "get_stats",
        "evaluate_shortlist",
        "save_job_evaluation",
        "verify_grounding",
        "generate_cv_pdf",
        "generate_cover_letter_pdf",
        "export_jobs_pdf",
        "update_application_status",
        "check_outreach_reminders",
    }

    prompts_resp = asyncio.run(srv.handle_message({"jsonrpc": "2.0", "id": 31, "method": "prompts/list"}))
    prompt_names = {p["name"] for p in prompts_resp["result"]["prompts"]}
    assert prompt_names == {"onboard_me", "daily_job_hunt", "tailor_and_apply", "setup_cloud_autopilot"}

    p_onboard = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 32,
                "method": "prompts/get",
                "params": {"name": "onboard_me", "arguments": {"resume_path": "resume.pdf"}},
            }
        )
    )
    assert "extract_resume_file" in p_onboard["result"]["messages"][0]["content"]["text"]

    p_tailor = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 33,
                "method": "prompts/get",
                "params": {"name": "tailor_and_apply", "arguments": {"job_id": "12"}},
            }
        )
    )
    assert "Job #12" in p_tailor["result"]["messages"][0]["content"]["text"]

    res_list = asyncio.run(srv.handle_message({"jsonrpc": "2.0", "id": 4, "method": "resources/list"}))
    uris = {r["uri"] for r in res_list["result"]["resources"]}
    assert uris == {
        "job-radar://stats",
        "job-radar://profile",
        "job-radar://watchlist",
        "job-radar://sources",
    }

    res_read = asyncio.run(
        srv.handle_message(
            {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "job-radar://stats"}}
        )
    )
    stats_data = json.loads(res_read["result"]["contents"][0]["text"])
    assert stats_data["total_jobs"] == 0


def test_mcp_end_to_end_host_llm_workflow(tmp_path: Path):
    srv = _make_server(tmp_path)

    # 1. init_workspace
    r_init = asyncio.run(
        srv.handle_message(
            {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "init_workspace", "arguments": {}}}
        )
    )
    assert r_init["result"]["isError"] is False
    assert (tmp_path / "config" / "profile.json").is_file()

    # 2. Seed SQLite with jobs & run prerank_jobs (pure-Python TF-IDF fallback)
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    upsert_jobs(
        [
            NormalizedJob(
                source="greenhouse",
                external_id="mcp-1",
                url="https://example.com/mcp-1",
                company="TelemetryAI",
                title="Junior Data Scientist",
                location="Remote - Worldwide",
                is_remote=True,
                description="Python, scikit-learn, telemetry anomaly detection, RAG pipelines.",
                raw_salary_text="$110,000/yr",
            ),
            NormalizedJob(
                source="remotive",
                external_id="mcp-2",
                url="https://example.com/mcp-2",
                company="USLockedCo",
                title="Data Scientist",
                location="Remote (US Only)",
                is_remote=True,
                description="US Only role.",
            ),
        ],
        db_path=srv.config.db_path,
        now=now,
    )

    r_pre = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 11,
                "method": "tools/call",
                "params": {"name": "prerank_jobs", "arguments": {"top_k": 5, "use_embeddings": False}},
            }
        )
    )
    pre_out = r_pre["result"]["structuredContent"]
    assert pre_out["eligible"] == 1
    assert pre_out["discarded"] == 1
    assert pre_out["shortlisted"] == 1

    # 3. search_jobs + get_job_details
    r_search = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "search_jobs", "arguments": {"route": "shortlisted"}},
            }
        )
    )
    jobs = r_search["result"]["structuredContent"]["jobs"]
    assert len(jobs) == 1
    jid = jobs[0]["job_id"]

    r_detail = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "get_job_details", "arguments": {"job_id": jid}},
            }
        )
    )
    assert r_detail["result"]["structuredContent"]["job"]["company"] == "TelemetryAI"

    # 4. verify_grounding catches fabricated "94%" and passes grounded claim
    r_bad = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 14,
                "method": "tools/call",
                "params": {
                    "name": "verify_grounding",
                    "arguments": {
                        "bullets": [
                            {"text": "Achieved 94% precision in production.", "source_claim_ids": ["work_telemetry_01"]}
                        ]
                    },
                },
            }
        )
    )
    assert r_bad["result"]["structuredContent"]["passed"] is False

    r_good = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 15,
                "method": "tools/call",
                "params": {
                    "name": "verify_grounding",
                    "arguments": {
                        "bullets": [
                            {
                                "text": "Monitored distributed telemetry across 120 field sites over 2 years.",
                                "source_claim_ids": ["work_telemetry_01"],
                            }
                        ]
                    },
                },
            }
        )
    )
    assert r_good["result"]["structuredContent"]["passed"] is True

    # 5. save_job_evaluation (Host-LLM mode)
    r_save = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 16,
                "method": "tools/call",
                "params": {
                    "name": "save_job_evaluation",
                    "arguments": {
                        "job_id": jid,
                        "trust_score": 92,
                        "trust_category": "legit",
                        "trust_reasoning": "Direct ATS posting with clear technical scope.",
                        "fit_score": 88,
                        "auth_tag": "keep_remote",
                        "decision": "apply_path_a",
                        "rationale": "Strong match on Python and telemetry.",
                        "missing_skills": ["Kubernetes"],
                        "bullets": [
                            {
                                "text": "Monitored distributed telemetry across 120 field sites over 2 years.",
                                "source_claim_ids": ["work_telemetry_01"],
                            }
                        ],
                        "outreach_message": "Hi TelemetryAI team, I reduced manual alarm triage overhead by 30% across 120 field sites.",
                        "outreach_claim_ids": ["work_telemetry_01"],
                    },
                },
            }
        )
    )
    save_out = r_save["result"]["structuredContent"]
    assert save_out["ok"] is True
    assert save_out["grounding_passed"] is True
    assert save_out["route"] == "Apply (Path A)"

    # 6. generate_cv_pdf, generate_cover_letter_pdf & export_jobs_pdf
    r_cv = asyncio.run(
        srv.handle_message(
            {"jsonrpc": "2.0", "id": 17, "method": "tools/call", "params": {"name": "generate_cv_pdf", "arguments": {"job_id": jid}}}
        )
    )
    cv_path = Path(r_cv["result"]["structuredContent"]["output_path"])
    assert cv_path.is_file() and cv_path.read_bytes().startswith(b"%PDF-1.4")
    assert "Alex_Rivera_" in cv_path.name

    r_cl = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 170,
                "method": "tools/call",
                "params": {"name": "generate_cover_letter_pdf", "arguments": {"job_id": jid}},
            }
        )
    )
    cl_sc = r_cl["result"]["structuredContent"]
    assert cl_sc["ok"] is True
    cl_path = Path(cl_sc["output_path"])
    assert cl_path.is_file() and cl_path.read_bytes().startswith(b"%PDF-1.4")
    assert cl_path.name.startswith("Alex_Rivera_Cover_Letter_")
    import io
    from pypdf import PdfReader
    cl_reader = PdfReader(io.BytesIO(cl_path.read_bytes()))
    assert cl_reader.metadata["/Title"] == "Alex Rivera - Cover Letter - Junior Data Scientist - TelemetryAI"
    assert cl_reader.metadata["/Author"] == "Alex Rivera"

    r_exp = asyncio.run(
        srv.handle_message(
            {"jsonrpc": "2.0", "id": 18, "method": "tools/call", "params": {"name": "export_jobs_pdf", "arguments": {"route": "eligible"}}}
        )
    )
    exp_path = Path(r_exp["result"]["structuredContent"]["output_path"])
    assert exp_path.is_file() and exp_path.read_bytes().startswith(b"%PDF-1.4")

    # 7. update_application_status + check_outreach_reminders
    r_app = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 19,
                "method": "tools/call",
                "params": {"name": "update_application_status", "arguments": {"job_id": jid, "action": "approve"}},
            }
        )
    )
    assert r_app["result"]["structuredContent"]["status"] == "approved"

    # Seed an outreach sent 6 days ago and verify reminder surfaces
    upsert_outreach_draft(srv.config.db_path, jid, "TelemetryAI", "Junior Data Scientist")
    mark_outreach_sent(srv.config.db_path, jid, now=datetime.now(timezone.utc) - timedelta(days=6))

    r_rem = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 20,
                "method": "tools/call",
                "params": {"name": "check_outreach_reminders", "arguments": {"mark_reminded": False}},
            }
        )
    )
    assert len(r_rem["result"]["structuredContent"]["day5_due"]) == 1

    # 8. get_stats
    r_stats = asyncio.run(
        srv.handle_message(
            {"jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": {"name": "get_stats", "arguments": {}}}
        )
    )
    stats = r_stats["result"]["structuredContent"]
    assert stats["total_jobs"] == 2
    assert stats["approved"] == 1


def test_mcp_zero_config_tools_resume_profile_watchlist_sources(tmp_path: Path):
    srv = _make_server(tmp_path)
    asyncio.run(
        srv.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "init_workspace", "arguments": {}}}
        )
    )

    # 1. extract_resume_file on .txt and generated .pdf
    txt_cv = tmp_path / "resume.txt"
    txt_cv.write_text("Jordan Lee\nToronto, Canada | +1-555-010-9999 | jordan@example.com\nBuilt Python ML pipelines with 95% uptime.", encoding="utf-8")
    r_txt = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "extract_resume_file", "arguments": {"file_path": str(txt_cv)}},
            }
        )
    )
    assert r_txt["result"]["structuredContent"]["ok"] is True
    assert "95% uptime" in r_txt["result"]["structuredContent"]["resume_text"]
    assert "phone" not in r_txt["result"]["structuredContent"]["parsed_cv"]
    assert r_txt["result"]["structuredContent"]["parsed_cv"]["name"] == "Jordan Lee"

    sample_prof = json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))
    pdf_bytes = generate_tailored_cv_pdf(
        {"job_id": 1, "title": "ML Engineer", "company": "Acme", "description": "Python"},
        sample_prof,
    )
    pdf_cv = tmp_path / "resume.pdf"
    pdf_cv.write_bytes(pdf_bytes)
    r_pdf = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "extract_resume_file", "arguments": {"file_path": str(pdf_cv)}},
            }
        )
    )
    assert r_pdf["result"]["structuredContent"]["ok"] is True
    assert "Alex Rivera" in r_pdf["result"]["structuredContent"]["resume_text"]

    # 2. save_profile creates versioned backup in profile_versions/
    r_prof = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "save_profile",
                    "arguments": {
                        "name": "Jordan Lee",
                        "location": "Toronto, Canada",
                        "display_location": "Remote (EST)",
                        "phone": "+1-555-010-9999",
                        "skill_groups": {"Languages": ["Python", "SQL"]},
                        "leadership": [{"role": "Mentor", "organization": "OpenData", "period": "2025 - Present", "highlights": ["Mentored fellows."]}],
                        "certifications": ["Cloud ML Cert (2025)"],
                        "claims": [
                            {"id": "exp_ml_01", "category": "experience", "text": "Built Python ML pipelines with 95% uptime."}
                        ],
                    },
                },
            }
        )
    )
    prof_out = r_prof["result"]["structuredContent"]
    assert prof_out["ok"] is True
    assert prof_out["profile_version"] == 2
    saved_v2 = json.loads((tmp_path / "config" / "profile_versions" / "profile_v2.json").read_text(encoding="utf-8"))
    assert "phone" not in saved_v2
    assert saved_v2["skill_groups"] == {"Languages": ["Python", "SQL"]}
    assert len(saved_v2["leadership"]) == 1
    assert saved_v2["certifications"] == ["Cloud ML Cert (2025)"]
    assert (tmp_path / "config" / "profile_versions" / "profile_v1.json").is_file()
    assert (tmp_path / "config" / "profile_versions" / "profile_v2.json").is_file()

    # 3. manage_watchlist add / list / remove
    r_wl_add = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "manage_watchlist",
                    "arguments": {
                        "action": "add",
                        "company": {"slug": "exampleco", "name": "ExampleCo", "ats_type": "ashby", "sector": "ai"},
                    },
                },
            }
        )
    )
    assert any(c["slug"] == "exampleco" for c in r_wl_add["result"]["structuredContent"]["companies"])

    r_wl_rm = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "manage_watchlist", "arguments": {"action": "remove", "slug": "exampleco"}},
            }
        )
    )
    assert not any(c["slug"] == "exampleco" for c in r_wl_rm["result"]["structuredContent"]["companies"])

    # 4. configure_sources toggle board + add/remove RSS feed
    r_src_add = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "configure_sources",
                    "arguments": {
                        "arbeitnow": {"enabled": False},
                        "add_rss_feed": {"name": "local_feed", "url": "https://jobs.example.org/rss.xml", "default_location": "Canada"},
                    },
                },
            }
        )
    )
    src_out = r_src_add["result"]["structuredContent"]["sources"]
    assert src_out["arbeitnow"]["enabled"] is False
    assert any(f["name"] == "local_feed" for f in src_out["rss_feeds"])

    r_src_rm = asyncio.run(
        srv.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "tools/call",
                "params": {"name": "configure_sources", "arguments": {"remove_rss_feed": "local_feed"}},
            }
        )
    )
    assert r_src_rm["result"]["structuredContent"]["sources"]["rss_feeds"] == []


def test_mcp_stdio_subprocess_clean_json_lines(tmp_path: Path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    env["JOB_AGENT_DB_PATH"] = str(tmp_path / "stdio.db")
    env["JOB_AGENT_PROFILE_PATH"] = str(ROOT / "config" / "profile.example.json")
    env["JOB_AGENT_CV_DIR"] = str(tmp_path / "cv")

    requests = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "prompts/list"}),
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "get_stats", "arguments": {}}}),
        ]
    ) + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "services.job_agent.mcp_server", "--transport", "stdio"],
        input=requests,
        text=True,
        capture_output=True,
        cwd=str(ROOT),
        env=env,
        timeout=20,
        check=True,
    )

    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 4  # notification produces no response line
    parsed = [json.loads(line) for line in lines]
    assert [p["id"] for p in parsed] == [1, 2, 3, 4]
    assert parsed[0]["result"]["serverInfo"]["name"] == "job-radar-mcp"
    assert len(parsed[1]["result"]["tools"]) == 18
    assert len(parsed[2]["result"]["prompts"]) == 4
    assert parsed[3]["result"]["structuredContent"]["total_jobs"] == 0


def test_mcp_streamable_http_app_and_auth(tmp_path: Path):
    srv = _make_server(tmp_path)
    mutations = 0

    def on_mutate() -> None:
        nonlocal mutations
        mutations += 1

    app = create_mcp_http_app(srv, api_key="secret-mcp-key", on_after_mutate=on_mutate)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"

    init_body = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}
    assert client.post("/mcp", json=init_body).status_code == 401

    headers = {"Authorization": "Bearer secret-mcp-key"}
    r1 = client.post("/mcp", json=init_body, headers=headers)
    assert r1.status_code == 200
    assert r1.json()["result"]["serverInfo"]["name"] == "job-radar-mcp"

    r2 = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "init_workspace", "arguments": {}}},
        headers=headers,
    )
    assert r2.status_code == 200
    assert r2.json()["result"]["structuredContent"]["ok"] is True
    assert mutations == 1
