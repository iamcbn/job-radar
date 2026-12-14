from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.job_agent.agents.comp_router import (
    FALLBACK_FX_RATES_USD,
    ROUTE_AUTO_DISCARD,
    ROUTE_PATH_A,
    ROUTE_PATH_B,
    ROUTE_SKIP,
    ROUTE_STRETCH,
    ROUTE_UNDISCLOSED,
    CompBaseline,
    fetch_fx_rates,
    load_comp_baseline,
    parse_salary_text,
    route_job,
)
from services.job_agent.agents.tailor_agent import tailor_job_with_grounding
from services.job_agent.db import init_db, upsert_jobs
from services.job_agent.discord_bot.digest import (
    build_digest_embed,
    format_alerts_telemetry,
)
from services.job_agent.pipeline import run_daily_pipeline
from services.job_agent.schemas import (
    FitExtraction,
    GroundedBullet,
    NormalizedJob,
    TailoredApplication,
    TrustAssessment,
)
from services.private_llm.client import PrivateLLMClient


def _sample_profile() -> dict[str, Any]:
    return json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))


def _baseline() -> CompBaseline:
    return CompBaseline(
        base_annual=45_000.0,
        bonus_annual=3_000.0,
        benefits_annual=2_000.0,
        path_a_min_uplift_pct=20.0,
        currency="GBP",
    )


def _trust(score: int = 88) -> TrustAssessment:
    return TrustAssessment(
        trust_score=score,
        category="scam" if score < 40 else ("ghost" if score <= 60 else "legit"),
        red_flags=["scam"] if score < 40 else [],
        reasoning="Test trust result.",
    )


def _fit(**overrides: Any) -> FitExtraction:
    defaults: dict[str, Any] = {
        "fit_score": 82,
        "auth_tag": "keep_remote",
        "path_b_signals": [],
        "decision": "apply_path_a",
        "missing_skills": [],
        "rationale": "Strong technical match.",
    }
    defaults.update(overrides)
    return FitExtraction(**defaults)


def test_comp_router_rules_and_fx():
    baseline = _baseline()  # total = 50,000 GBP; Path A threshold (+20%) = 60,000 GBP
    fx = dict(FALLBACK_FX_RATES_USD)  # 1 USD = 0.79 GBP => $90,000 = 71,100 GBP

    # 1. Path A pass
    res_a = route_job(
        {"title": "Telemetry Data Scientist", "raw_salary_text": "$85,000 - $95,000/yr"},
        _trust(90),
        _fit(fit_score=85),
        baseline,
        fx,
    )
    assert res_a.route == ROUTE_PATH_A
    assert res_a.caution_trust is False

    # 2. Path B with mentorship/conversion -> Path B — Your Call
    res_b = route_job(
        {"title": "ML Intern", "raw_salary_text": "$1,500/month"},
        _trust(85),
        _fit(
            fit_score=68,
            path_b_signals=["structured mentorship", "full-time conversion"],
            is_junior_or_intern=True,
        ),
        baseline,
        fx,
    )
    assert res_b.route == ROUTE_PATH_B

    # 3. Below baseline without upside -> Skip
    res_skip = route_job(
        {"title": "Junior Data Analyst", "raw_salary_text": "$1,500/month"},
        _trust(85),
        _fit(fit_score=65, path_b_signals=[]),
        baseline,
        fx,
    )
    assert res_skip.route == ROUTE_SKIP

    # 4. Undisclosed high-fit -> Apply (Comp Undisclosed — Check)
    res_undisclosed = route_job(
        {"title": "Clinical NLP Engineer", "raw_salary_text": None},
        _trust(88),
        _fit(fit_score=80, auth_tag="keep_remote"),
        baseline,
        fx,
    )
    assert res_undisclosed.route == ROUTE_UNDISCLOSED

    # 5. Low trust (<40) -> auto_discard; 40..70 -> caution_trust badge
    res_discard = route_job({"title": "Data Entry"}, _trust(25), None, baseline, fx)
    assert res_discard.route == ROUTE_AUTO_DISCARD
    res_caution = route_job(
        {"title": "Data Scientist", "raw_salary_text": None},
        _trust(55),
        _fit(fit_score=78),
        baseline,
        fx,
    )
    assert res_caution.route == ROUTE_UNDISCLOSED
    assert res_caution.caution_trust is True

    # 6. Missing 2-4 skills -> Stretch; geo-ineligible -> Skip
    res_stretch = route_job(
        {"title": "ML Engineer", "raw_salary_text": None},
        _trust(85),
        _fit(fit_score=60, missing_skills=["Kubernetes", "Rust", "Kafka"]),
        baseline,
        fx,
    )
    assert res_stretch.route == ROUTE_STRETCH

    res_geo = route_job(
        {"title": "Data Scientist", "raw_salary_text": "$150,000/yr"},
        _trust(90),
        _fit(fit_score=95, auth_tag="discard"),
        baseline,
        fx,
    )
    assert res_geo.route == ROUTE_SKIP

    # 7. Unclear remote high-fit rescue
    res_unclear_remote = route_job(
        {"title": "AI Engineer", "location": "Remote", "is_remote": True, "raw_salary_text": None},
        _trust(90),
        _fit(fit_score=82, auth_tag="review_unclear"),
        baseline,
        fx,
    )
    assert res_unclear_remote.route == ROUTE_UNDISCLOSED
    assert res_unclear_remote.caution_trust is True
    assert "verify geo" in res_unclear_remote.safe_comp_label.lower()

    # 8. Local market role is rescued when local_locations matches.
    res_local_onsite = route_job(
        {
            "title": "Telemetry Data Analyst",
            "location": "London, UK",
            "is_remote": False,
            "raw_salary_text": None,
        },
        _trust(90),
        _fit(fit_score=84, auth_tag="discard"),
        baseline,
        fx,
        local_locations=["London", "UK"],
    )
    assert res_local_onsite.route == ROUTE_UNDISCLOSED
    assert res_local_onsite.auth_tag == "keep_remote"

    # 9. Without private baseline (local MCP optional mode), disclosed comp routes cleanly by fit.
    res_no_baseline = route_job(
        {"title": "Applied AI Engineer", "raw_salary_text": "$120,000/yr"},
        _trust(92),
        _fit(fit_score=88),
        None,
        fx,
    )
    assert res_no_baseline.route == ROUTE_PATH_A
    assert "Disclosed comp" in res_no_baseline.safe_comp_label

    # 10. Salary parsing edge cases
    eur_comp = parse_salary_text("EUR 5,000/month")
    assert eur_comp is not None and eur_comp.currency == "EUR" and eur_comp.annual_amount == 60_000.0
    assert parse_salary_text("Python 3 and SQL") is None


def test_fx_offline_fallback_and_secret_loading():
    def failing_handler(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline")

    async def _fetch() -> dict[str, float]:
        async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as c:
            return await fetch_fx_rates(client=c)

    rates = asyncio.run(_fetch())
    assert rates == FALLBACK_FX_RATES_USD

    assert load_comp_baseline({}, optional=True) is None

    loaded = load_comp_baseline(
        {
            "CURRENT_COMP_CURRENCY": "USD",
            "CURRENT_BASE_ANNUAL": "80,000",
            "CURRENT_BONUS_ANNUAL": "5000",
            "CURRENT_BENEFITS_ANNUAL": "5000",
            "PATH_A_MIN_UPLIFT_PCT": "25",
        }
    )
    assert loaded is not None
    assert loaded.total_annual == 90_000.0
    assert loaded.path_a_threshold == 112_500.0


def test_privacy_assertion_no_baseline_leak_in_discord_json():
    secret_base = "45678"
    secret_bonus = "3456"
    secret_total = "51234"
    baseline = CompBaseline(
        base_annual=45678.0,
        bonus_annual=3456.0,
        benefits_annual=2100.0,
        path_a_min_uplift_pct=20.0,
        currency="GBP",
    )
    fx = dict(FALLBACK_FX_RATES_USD)

    routing = route_job(
        {"title": "Telemetry DS", "raw_salary_text": "$120,000/yr"},
        _trust(92),
        _fit(fit_score=90),
        baseline,
        fx,
    )
    record = {
        "job_id": 7,
        "source": "greenhouse",
        "title": "Telemetry DS",
        "company": "SensorCo",
        "url": "https://example.com/jobs/7",
        "repost_count": 0,
        "trust_score": 92,
        "caution_trust": routing.caution_trust,
        "fit_score": 90,
        "auth_tag": "keep_remote",
        "route": routing.route,
        "safe_comp_label": routing.safe_comp_label,
        "path_b_signals": routing.path_b_signals,
        "missing_skills": ["Spark"],
        "draft": {
            "bullets": [{"text": "Monitored distributed telemetry across 120 field sites.", "source_claim_ids": ["work_telemetry_01"]}],
            "outreach_message": "Hi team, I reduced manual alarm triage overhead by 30%.",
            "linkedin_search_query": '"Head of Data" "SensorCo"',
        },
    }
    embed_json = json.dumps(build_digest_embed(record))
    alerts_text = format_alerts_telemetry(
        {
            "shortlisted": 5,
            "dropped_low_trust": 1,
            "apply_path_a": 1,
            "apply_undisclosed": 1,
            "path_b": 1,
            "stretch": 1,
            "gpu_wall_seconds": 12.34,
            "grounding_failures": 0,
        }
    )

    for forbidden in (secret_base, "45,678", secret_bonus, "3,456", secret_total, "51,234"):
        assert forbidden not in embed_json
        assert forbidden not in alerts_text


def test_grounding_gate_retries_and_strips_invented_metric():
    profile = _sample_profile()
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            payload = TailoredApplication(
                bullets=[
                    GroundedBullet(
                        text="Achieved 99% accuracy across 500 field sites.",
                        source_claim_ids=["work_telemetry_01"],
                    )
                ],
                outreach_message="Hi SensorCo, I improved accuracy by 99%.",
                outreach_claim_ids=["work_telemetry_01"],
                linkedin_search_query='"Head of Data" "SensorCo"',
            )
        else:
            payload = TailoredApplication(
                bullets=[
                    GroundedBullet(
                        text="Monitored distributed telemetry across 120 field sites over 2 years.",
                        source_claim_ids=["work_telemetry_01"],
                    ),
                    GroundedBullet(
                        text="Scaled pipeline across 500 field sites.",
                        source_claim_ids=["work_telemetry_01"],
                    ),
                ],
                outreach_message="Hi SensorCo, I reduced manual alarm triage overhead by 30% across 120 field sites.",
                outreach_claim_ids=["work_telemetry_01"],
                linkedin_search_query='"Head of Data" "SensorCo"',
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": payload.model_dump_json()}}]})

    async def _run():
        async with PrivateLLMClient(
            base_url="https://private-llm.modal.run",
            api_key="tok",
            transport=httpx.MockTransport(handler),
        ) as client:
            return await tailor_job_with_grounding(
                {"id": 1, "company": "SensorCo", "title": "Telemetry DS", "description": "Telemetry ML"},
                profile,
                _fit(),
                client,
                "Qwen/Qwen2.5-14B-Instruct-AWQ",
            )

    res = asyncio.run(_run())
    assert calls == 2
    assert res.grounding_retries == 1
    assert res.dropped_bullets == 1
    assert res.grounding_failed is True
    assert len(res.bullets) == 1
    assert "120 field sites" in res.bullets[0].text
    assert "500" not in res.bullets[0].text
    assert "30%" in res.outreach_message


def test_end_to_end_pipeline_dry_run_to_sqlite(tmp_path: Path):
    db_path = str(tmp_path / "jobs.db")
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(_sample_profile()), encoding="utf-8")
    init_db(db_path)

    now = datetime(2026, 12, 5, 5, 0, tzinfo=timezone.utc)
    jobs = [
        NormalizedJob(
            source="greenhouse",
            external_id="j1",
            url="https://example.com/1",
            company="EnergyIoT",
            title="Telemetry Data Scientist",
            location="Remote - Worldwide",
            is_remote=True,
            raw_salary_text="$120,000/yr",
            description="Telemetry anomaly detection",
        ),
        NormalizedJob(
            source="remotive",
            external_id="j4",
            url="https://example.com/4",
            company="ShadyCo",
            title="Data Analyst",
            location="Remote",
            is_remote=True,
            description="Telegram interview and upfront fee.",
        ),
    ]
    upsert_jobs(jobs, db_path=db_path, now=now - timedelta(days=2))
    with sqlite3.connect(db_path) as conn:
        conn.execute("UPDATE jobs SET eligible = 1, shortlisted = 1, prerank_score = 0.8")
        conn.commit()

    def llm_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        schema_name = body["response_format"]["json_schema"]["name"]
        prompt = body["messages"][-1]["content"]

        if schema_name == "TrustAssessment":
            if "ShadyCo" in prompt:
                out = TrustAssessment(
                    trust_score=15, category="scam", red_flags=["scam:fee"], reasoning="Scam."
                ).model_dump_json()
            else:
                out = TrustAssessment(
                    trust_score=90, category="legit", red_flags=[], reasoning="Clean."
                ).model_dump_json()
        elif schema_name == "FitExtraction":
            out = _fit(fit_score=88, auth_tag="keep_remote").model_dump_json()
        else:
            out = TailoredApplication(
                bullets=[
                    GroundedBullet(
                        text="Monitored distributed telemetry across 120 field sites over 2 years.",
                        source_claim_ids=["work_telemetry_01"],
                    )
                ],
                outreach_message="Hi EnergyIoT team, I reduced manual alarm triage overhead by 30% across 120 field sites.",
                outreach_claim_ids=["work_telemetry_01"],
                linkedin_search_query='"Head of Data" "EnergyIoT"',
            ).model_dump_json()
        return httpx.Response(200, json={"choices": [{"message": {"content": out}}]})

    async def _run() -> dict[str, Any]:
        async with PrivateLLMClient(
            base_url="https://private-llm.modal.run",
            api_key="tok",
            transport=httpx.MockTransport(llm_handler),
        ) as llm:
            return await run_daily_pipeline(
                db_path=db_path,
                profile_path=str(profile_path),
                llm_client=llm,
                env={
                    "CURRENT_COMP_CURRENCY": "USD",
                    "CURRENT_BASE_ANNUAL": "60000",
                    "PATH_A_MIN_UPLIFT_PCT": "20",
                },
                post_to_discord=False,
            )

    telemetry = asyncio.run(_run())
    assert telemetry["shortlisted"] == 2
    assert telemetry["apply_path_a"] == 1
    assert telemetry["dropped_low_trust"] == 1
    assert telemetry["tailored"] == 1
    assert telemetry["grounding_failures"] == 0


def test_penalize_off_target_clinical_role():
    from services.job_agent.agents.fit_agent import penalize_off_target_role_fit

    med_lab = {"title": "Medical Laboratory Scientist", "description": "Hematology and specimen collection."}
    inflated = _fit(fit_score=84, decision="apply_path_a", rationale="Strong healthcare background.")
    penalized = penalize_off_target_role_fit(med_lab, inflated, profile=_sample_profile())
    assert penalized.fit_score == 25
    assert penalized.decision == "skip"
    assert "Penalty" in penalized.rationale

    mls_profile = {
        "positioning_tiers": [
            {"tier": 1, "name": "Diagnostics", "target_roles": ["Medical Laboratory Scientist", "Clinical Scientist", "MLS"]}
        ],
        "skills": ["Hematology", "MLSCN", "Phlebotomy"],
    }
    kept = penalize_off_target_role_fit(
        {"title": "Medical Laboratory Scientist", "description": "Hematology, phlebotomy, and MLSCN diagnostics."},
        _fit(fit_score=84, decision="apply_path_a"),
        profile=mls_profile,
    )
    assert kept.fit_score == 84
    assert kept.decision == "apply_path_a"

    bio_ml = {"title": "Bioinformatics Data Scientist", "description": "PyTorch protein modeling."}
    kept = penalize_off_target_role_fit(bio_ml, inflated, profile=_sample_profile())
    assert kept.fit_score == 84
