from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from nacl.signing import SigningKey

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.job_agent.agents.growth_agent import (
    build_growth_embed,
    collect_growth_metrics,
    parse_github_repo_target,
    run_sandbox_pytest,
)
from services.job_agent.db import get_skill_mastery, init_db
from services.job_agent.discord_bot.chat_assistant import execute_slash_command
from services.job_agent.discord_bot.webhook import create_webhook_app, execute_button_action
from services.job_agent.schemas import GrowthDefenseGrade, GrowthDefenseQuestions, WeeklyGrowthSprint
from services.private_llm.client import PrivateLLMClient


def _sign(signing_key: SigningKey, timestamp: str, body: bytes) -> dict[str, str]:
    sig = signing_key.sign(timestamp.encode("utf-8") + body).signature.hex()
    return {"X-Signature-Ed25519": sig, "X-Signature-Timestamp": timestamp}


def test_parse_github_repo_target_rejects_unsafe_inputs():
    clone_url, ref, path = parse_github_repo_target(
        "https://github.com/example-user/ml-ai-drills/tree/main",
        "phase1/sql_drills",
    )
    assert clone_url == "https://github.com/example-user/ml-ai-drills.git"
    assert ref == "main"
    assert path == "phase1/sql_drills"

    for bad_url in (
        "http://github.com/example-user/ml-ai-drills",
        "https://gitlab.com/example-user/ml-ai-drills",
        "https://github.com/example-user/ml-ai-drills;rm -rf /",
        "https://github.com/-bad/repo",
        "https://github.com/example-user/repo/../other",
    ):
        with pytest.raises(ValueError):
            parse_github_repo_target(bad_url)

    for bad_path in ("../secret", "/etc/passwd", "-rf", "a;b", "dir/$(whoami)"):
        with pytest.raises(ValueError):
            parse_github_repo_target("https://github.com/example-user/ml-ai-drills", bad_path)


def test_run_sandbox_pytest_pass_fail_and_empty_repo(tmp_path: Path):
    repo_ok = tmp_path / "repo_ok"
    (repo_ok / "phase1").mkdir(parents=True)
    (repo_ok / "phase1" / "calc.py").write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
    (repo_ok / "phase1" / "test_calc.py").write_text(
        "from phase1.calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )
    res_ok = run_sandbox_pytest(
        "https://github.com/example-user/ml-ai-drills",
        "phase1",
        local_repo_dir=str(repo_ok),
    )
    assert res_ok["passed"] is True
    assert res_ok["exit_code"] == 0
    assert "def add" in res_ok["code_snippet"]

    repo_fail = tmp_path / "repo_fail"
    repo_fail.mkdir()
    (repo_fail / "test_bad.py").write_text("def test_fail():\n    assert 1 == 2\n", encoding="utf-8")
    res_fail = run_sandbox_pytest(
        "https://github.com/example-user/ml-ai-drills",
        local_repo_dir=str(repo_fail),
    )
    assert res_fail["passed"] is False
    assert res_fail["exit_code"] != 0

    repo_empty = tmp_path / "repo_empty"
    repo_empty.mkdir()
    (repo_empty / "notes.py").write_text("x = 1\n", encoding="utf-8")
    res_empty = run_sandbox_pytest(
        "https://github.com/example-user/ml-ai-drills",
        local_repo_dir=str(repo_empty),
    )
    assert res_empty["passed"] is False
    assert res_empty["exit_code"] == 5
    assert "No pytest tests collected" in res_empty["summary"]


def test_growth_gates_e2e_and_webhook_routing(tmp_path: Path):
    # 1. Webhook accepts /growth slash command and growth_promote / growth_keep buttons
    sk = SigningKey.generate()
    pub_hex = sk.verify_key.encode().hex()
    spawned_cmds: list[str] = []
    spawned_acts: list[tuple[str, int]] = []
    app_client = TestClient(
        create_webhook_app(
            public_key=pub_hex,
            spawn_command=lambda name, opts, chan, tok: spawned_cmds.append(name),
            spawn_action=lambda action, jid, tok: spawned_acts.append((action, jid)),
        )
    )
    cmd_body = json.dumps({"type": 2, "channel_id": "g1", "token": "t1", "data": {"name": "growth"}}).encode("utf-8")
    assert app_client.post("/", content=cmd_body, headers=_sign(sk, "1700000300", cmd_body)).status_code == 200
    assert spawned_cmds == ["growth"]

    for act in ("growth_promote", "growth_keep"):
        btn_body = json.dumps({"type": 3, "token": "t2", "data": {"custom_id": f"{act}:7"}}).encode("utf-8")
        assert app_client.post("/", content=btn_body, headers=_sign(sk, "1700000301", btn_body)).status_code == 200
    assert spawned_acts == [("growth_promote", 7), ("growth_keep", 7)]

    # 2. Seed DB + profile
    db_path = str(tmp_path / "growth.db")
    init_db(db_path)
    profile_path = tmp_path / "profile.json"
    example = json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))
    example["profile_version"] = 1
    profile_path.write_text(json.dumps(example), encoding="utf-8")

    # Build a small passing local test repo for sandbox_runner
    repo_dir = tmp_path / "drills"
    (repo_dir / "sql").mkdir(parents=True)
    (repo_dir / "sql" / "window.py").write_text(
        "def rolling_avg(vals: list[float]) -> float:\n    return sum(vals) / len(vals)\n",
        encoding="utf-8",
    )
    (repo_dir / "sql" / "test_window.py").write_text(
        "from sql.window import rolling_avg\n\ndef test_avg():\n    assert rolling_avg([2.0, 4.0]) == 3.0\n",
        encoding="utf-8",
    )

    dc_patches: list[dict[str, Any]] = []

    def dc_handler(req: httpx.Request) -> httpx.Response:
        dc_patches.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(200, json={"id": "msg-1"})

    grade_scores = iter([65, 88, 92])

    def llm_handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        schema_name = ((body.get("response_format") or {}).get("json_schema") or {}).get("name", "")
        if "GrowthDefenseQuestions" in schema_name:
            user_txt = body["messages"][-1]["content"]
            if "Prior Code:" in user_txt:
                payload = GrowthDefenseQuestions(questions=["What happens if vals is empty in rolling_avg?"])
            else:
                payload = GrowthDefenseQuestions(
                    questions=[
                        "Why does rolling_avg divide by len(vals) without guarding empty input?",
                        "What SQL window frame computes a 3-row moving average?",
                        "How would you handle NULLs before averaging?",
                    ]
                )
            return httpx.Response(200, json={"choices": [{"message": {"content": payload.model_dump_json()}}]})
        score = next(grade_scores)
        grade = GrowthDefenseGrade(
            score=score,
            passed=(score >= 80),
            feedback=f"Scored {score}/100 on code defense.",
            missing_concepts=[] if score >= 80 else ["Empty list guard"],
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": grade.model_dump_json()}}]})

    env = {"DISCORD_APPLICATION_ID": "app-1", "DISCORD_BOT_TOKEN": "bot-1"}
    day0 = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    day5 = day0 + timedelta(days=5)
    day15 = day0 + timedelta(days=15)

    def local_sandbox(repo_url: str, target_path: str) -> dict[str, Any]:
        res = run_sandbox_pytest(repo_url, target_path, local_repo_dir=str(repo_dir))
        res["commit_sha"] = "abc1234deadbeef"
        return res

    async def _run_e2e():
        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(dc_handler)) as dc,
            PrivateLLMClient(
                base_url="https://private-llm.modal.run",
                api_key="tok",
                transport=httpx.MockTransport(llm_handler),
            ) as llm,
        ):
            r_sub = await execute_slash_command(
                "growth",
                {"action": "submit", "skill": "SQL Window Functions", "repo": "https://github.com/example-user/ml-ai-drills", "path": "sql"},
                "chan-g",
                "tok-1",
                db_path=db_path,
                profile_path=profile_path,
                sandbox_runner=local_sandbox,
                llm_client=llm,
                discord_client=dc,
                env=env,
                now=day0,
            )
            r_def_fail = await execute_slash_command(
                "growth",
                {"action": "defend", "skill": "SQL Window Functions", "answer": "It divides sum by len."},
                "chan-g",
                "tok-2",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                discord_client=dc,
                env=env,
                now=day0,
            )
            r_def_pass = await execute_slash_command(
                "growth",
                {"action": "defend", "skill": "SQL Window Functions", "answer": "Empty list raises ZeroDivisionError; ROWS BETWEEN 2 PRECEDING AND CURRENT ROW handles 3-row average and COALESCE/NULL semantics."},
                "chan-g",
                "tok-3",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                discord_client=dc,
                env=env,
                now=day0,
            )
            r_early_promote = await execute_slash_command(
                "growth",
                {"action": "promote", "skill": "SQL Window Functions"},
                "chan-g",
                "tok-4",
                db_path=db_path,
                profile_path=profile_path,
                discord_client=dc,
                env=env,
                now=day5,
            )
            r_early_retain = await execute_slash_command(
                "growth",
                {"action": "retain", "skill": "SQL Window Functions"},
                "chan-g",
                "tok-5",
                db_path=db_path,
                profile_path=profile_path,
                discord_client=dc,
                env=env,
                now=day5,
            )
            metrics_due = collect_growth_metrics(db_path, now=day15)
            r_retain = await execute_slash_command(
                "growth",
                {"action": "retain", "skill": "SQL Window Functions"},
                "chan-g",
                "tok-6",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                discord_client=dc,
                env=env,
                now=day15,
            )
            r_ret_def = await execute_slash_command(
                "growth",
                {"action": "defend", "skill": "SQL Window Functions", "answer": "Guard if not vals: raise ValueError before dividing."},
                "chan-g",
                "tok-7",
                db_path=db_path,
                profile_path=profile_path,
                llm_client=llm,
                discord_client=dc,
                env=env,
                now=day15,
            )
            row_id = get_skill_mastery(db_path, skill_name="SQL Window Functions")["id"]
            r_btn = await execute_button_action(
                "growth_promote",
                row_id,
                "tok-8",
                db_path=db_path,
                profile_path=profile_path,
                discord_client=dc,
                env=env,
                now=day15,
            )
            r_status = await execute_slash_command(
                "growth",
                {"action": "status"},
                "chan-g",
                "tok-9",
                db_path=db_path,
                profile_path=profile_path,
                discord_client=dc,
                env=env,
                now=day15,
            )
            return r_sub, r_def_fail, r_def_pass, r_early_promote, r_early_retain, metrics_due, r_retain, r_ret_def, r_btn, r_status

    r_sub, r_def_fail, r_def_pass, r_early_promote, r_early_retain, metrics_due, r_retain, r_ret_def, r_btn, r_status = asyncio.run(_run_e2e())

    assert r_sub["ok"] is True and len(r_sub["questions"]) == 3
    assert r_def_fail["ok"] is False and r_def_fail["score"] == 65
    assert r_def_pass["ok"] is True and r_def_pass["score"] == 88
    assert r_early_promote["ok"] is False
    assert r_early_retain["ok"] is False and r_early_retain["locked"] is True
    assert "SQL Window Functions" in metrics_due["retention_due"]
    embed_due = build_growth_embed(
        metrics_due,
        WeeklyGrowthSprint(
            focus_skills=["SQL Window Functions"],
            micro_project_title="Window Drill",
            micro_project_steps=["Write 3 rolling queries"],
            estimated_hours=4,
            rationale="Core DS/MLE gap",
        ),
    )
    assert any("Retention Checks Due" in f["name"] for f in embed_due["fields"])
    assert r_retain["ok"] is True
    assert r_ret_def["ok"] is True and r_ret_def["components"][0]["components"][0]["custom_id"].startswith("growth_promote:")
    assert r_btn["ok"] is True and r_btn["profile_version"] == 2
    assert r_status["ok"] is True and r_status["tracked_count"] == 1

    updated_profile = json.loads(profile_path.read_text(encoding="utf-8"))
    assert updated_profile["profile_version"] == 2
    assert "SQL Window Functions" in updated_profile["skills"]
    assert any(c.get("id") == "growth_sql_window_functions" and "abc1234" in c.get("text", "") for c in updated_profile["claims"])
    assert (tmp_path / "profile_versions" / "profile_v1.json").is_file()
    assert (tmp_path / "profile_versions" / "profile_v2.json").is_file()
    assert get_skill_mastery(db_path, skill_name="SQL Window Functions")["status"] == "promoted"
