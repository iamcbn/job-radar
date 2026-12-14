from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.job_agent.db import init_db, upsert_jobs
from services.job_agent.filters.prerank import (
    filter_and_prerank,
    format_preview_embed,
    rank_jobs,
)
from services.job_agent.filters.rules import TargetingConfig, apply_rules
from services.job_agent.schemas import NormalizedJob


def _sample_profile() -> dict:
    return json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))


def test_config_driven_work_auth_rules():
    profile = _sample_profile()
    cfg = TargetingConfig.from_profile(profile)

    us_only = apply_rules(
        title="Data Scientist",
        location="Remote (US Only)",
        description="Build ML models in Python.",
        is_remote=True,
        config=cfg,
    )
    assert us_only.auth_tag == "discard"
    assert us_only.eligible is False
    assert "auth:excluded" in us_only.rule_flags

    worldwide = apply_rules(
        title="Junior ML Engineer",
        location="Remote - Worldwide",
        description="PyTorch and NLP.",
        is_remote=True,
        config=cfg,
    )
    assert worldwide.auth_tag == "keep_remote"
    assert worldwide.eligible is True

    visa = apply_rules(
        title="Data Scientist",
        location="Berlin, Germany",
        description="Visa sponsorship available for international candidates.",
        is_remote=False,
        config=cfg,
    )
    assert visa.auth_tag == "keep_visa"
    assert visa.eligible is True

    unclear_remote = apply_rules(
        title="Associate Data Scientist",
        location="Remote",
        description="Python and SQL.",
        is_remote=True,
        config=cfg,
    )
    assert unclear_remote.auth_tag == "review_unclear"
    assert unclear_remote.eligible is True

    # Local market configured in profile.example.json (London / UK) is allowed onsite.
    local_onsite = apply_rules(
        title="Junior Data Scientist",
        location="London, UK",
        description="Python and SQL.",
        is_remote=False,
        config=cfg,
    )
    assert local_onsite.auth_tag == "keep_remote"
    assert local_onsite.eligible is True

    # Onsite outside configured local_locations without sponsorship is discarded.
    onsite_abroad = apply_rules(
        title="Data Scientist",
        location="Tokyo, Japan",
        description="Join our office onsite.",
        is_remote=False,
        config=cfg,
    )
    assert onsite_abroad.auth_tag == "discard"
    assert onsite_abroad.eligible is False
    assert "auth:onsite_outside_local" in onsite_abroad.rule_flags

    # Changing local_locations dynamically shifts the local market!
    berlin_cfg = TargetingConfig.from_profile(
        {
            "work_authorization": {
                "local_locations": ["Berlin", "Germany"],
                "allowed_modes": ["remote_worldwide", "remote_emea", "local"],
                "requires_visa_sponsorship": True,
            }
        }
    )
    berlin_onsite = apply_rules(
        title="Junior Data Scientist",
        location="Berlin, Germany",
        description="Python and SQL.",
        is_remote=False,
        config=berlin_cfg,
    )
    assert berlin_onsite.auth_tag == "keep_remote"
    assert berlin_onsite.eligible is True

    # Explicit no-sponsorship abroad still discards when requires_visa_sponsorship=True.
    sf_locked = apply_rules(
        title="Data Scientist",
        location="San Francisco, CA / Remote",
        description="No visa sponsorship available.",
        is_remote=True,
        config=berlin_cfg,
    )
    assert sf_locked.auth_tag == "discard"
    assert sf_locked.eligible is False


def test_seniority_and_role_filters():
    cfg = TargetingConfig.from_profile(_sample_profile())
    assert apply_rules("Staff ML Engineer", "Remote - Worldwide", config=cfg).eligible is False
    assert apply_rules("VP of Data Science", "Remote - Worldwide", config=cfg).eligible is False
    assert apply_rules("Senior Data Scientist", "Remote - Worldwide", config=cfg).eligible is False
    assert apply_rules("Sr. ML Engineer", "Remote - Worldwide", config=cfg).eligible is False
    assert apply_rules("Lead Data Scientist", "Remote - Worldwide", config=cfg).eligible is False
    assert apply_rules("Account Executive", "Remote - Worldwide", config=cfg).eligible is False

    senior_yrs = apply_rules(
        title="Data Scientist",
        location="Remote - Worldwide",
        description="Requires 5+ years of ML experience.",
        is_remote=True,
        config=cfg,
    )
    assert senior_yrs.eligible is False
    assert "seniority:too_senior" in senior_yrs.rule_flags

    for title in ("Junior ML Engineer", "Data Science Intern", "Analytics Engineer", "Clinical Data Scientist", "Bioinformatics Scientist"):
        res = apply_rules(title=title, location="Remote - Worldwide", is_remote=True, config=cfg)
        assert res.eligible is True

    for bad_title in ("Medical Laboratory Scientist", "Med Lab Science Intern", "Pharmacist", "KYC Analyst"):
        bad = apply_rules(title=bad_title, location="Remote - Worldwide", is_remote=True, config=cfg)
        assert bad.eligible is False
        assert "role:unrelated_dept" in bad.rule_flags

    custom_lab_cfg = TargetingConfig.from_profile(
        {"targeting": {"target_role_keywords": ["medical laboratory"]}}
    )
    assert apply_rules(title="Medical Laboratory Scientist", location="Remote - Worldwide", is_remote=True, config=custom_lab_cfg).eligible is True

    tier_only_mls_cfg = TargetingConfig.from_profile(
        {"positioning_tiers": [{"tier": 1, "name": "Diagnostics", "target_roles": ["Medical Laboratory Scientist", "Clinical Scientist", "MLS"]}]}
    )
    assert apply_rules(title="Medical Laboratory Scientist", location="Remote - Worldwide", is_remote=True, config=tier_only_mls_cfg).eligible is True
    assert apply_rules(title="Clinical Scientist", location="Remote - Worldwide", is_remote=True, config=tier_only_mls_cfg).eligible is True
    assert apply_rules(title="Data Scientist", location="Remote - Worldwide", is_remote=True, config=tier_only_mls_cfg).eligible is False


def test_scam_flags():
    cfg = TargetingConfig.from_profile(_sample_profile())
    scam = apply_rules(
        title="Junior Data Analyst",
        location="Remote - Worldwide",
        description="Telegram interview only. Pay a $150 laptop fee upfront before onboarding.",
        is_remote=True,
        config=cfg,
    )
    assert scam.eligible is False
    assert "scam:messaging_interview" in scam.rule_flags
    assert "scam:upfront_fee" in scam.rule_flags

    webmail = apply_rules(
        title="ML Engineer",
        location="Remote - Worldwide",
        description="Send CV to hiring.lead@gmail.com to apply.",
        is_remote=True,
        config=cfg,
    )
    assert webmail.eligible is False
    assert "scam:free_webmail" in webmail.rule_flags

    crypto = apply_rules(
        title="Data Scientist",
        location="Remote - Worldwide",
        description="We send a cashier's check for home office setup and crypto wallet verification.",
        is_remote=True,
        config=cfg,
    )
    assert crypto.eligible is False
    assert "scam:crypto_check_deposit" in crypto.rule_flags


def test_keyword_fallback_and_minilm_rank_ml_above_marketing():
    profile = _sample_profile()
    now = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc)
    ml_job = {
        "id": 1,
        "title": "Junior Data Scientist - Telemetry",
        "company": "GridSensors",
        "description": "Build time-series anomaly detection and predictive models using Python and scikit-learn.",
        "published_at": (now - timedelta(hours=6)).isoformat(),
        "created_at": now.isoformat(),
    }
    marketing_job = {
        "id": 2,
        "title": "Social Media Brand Coordinator",
        "company": "AdCo",
        "description": "Manage Instagram campaigns, influencer partnerships, copywriting, and event sponsorships.",
        "published_at": (now - timedelta(days=5)).isoformat(),
        "created_at": now.isoformat(),
    }

    # Test pure-Python TF-IDF fallback (no PyTorch required).
    ranked_kw = rank_jobs(
        [marketing_job, ml_job],
        profile=profile,
        company_sectors={"GridSensors": "energy"},
        now=now,
        use_embeddings=False,
    )
    assert ranked_kw[0][0]["id"] == 1
    assert ranked_kw[0][1] > ranked_kw[1][1]


def test_filter_and_prerank_end_to_end_and_quotas(tmp_path: Path):
    db_path = str(tmp_path / "jobs.db")
    profile_path = tmp_path / "profile.json"
    profile_path.write_text(json.dumps(_sample_profile()), encoding="utf-8")
    init_db(db_path)

    now = datetime(2026, 12, 5, 0, 0, tzinfo=timezone.utc)
    jobs = [
        NormalizedJob(
            source="greenhouse",
            external_id="1",
            url="https://example.com/1",
            company="EnergyAI",
            title="Junior Data Scientist",
            location="Remote - Worldwide",
            is_remote=True,
            description="Time-series anomaly detection on sensor telemetry in Python.",
            published_at=(now - timedelta(hours=5)).isoformat(),
        ),
        NormalizedJob(
            source="lever",
            external_id="2",
            url="https://example.com/2",
            company="LocalCo",
            title="Data Analyst",
            location="London, UK",
            is_remote=False,
            description="Maintain business spreadsheets and SQL reporting dashboards.",
            published_at=(now - timedelta(days=4)).isoformat(),
        ),
        NormalizedJob(
            source="path_c_fellowship",
            external_id="spar",
            url="https://sparai.org/",
            company="SPAR",
            title="SPAR - Remote Alignment Research Fellowship",
            location="Remote - Worldwide",
            is_remote=True,
            description="Mentored AI safety fellowship.",
        ),
        NormalizedJob(
            source="remotive",
            external_id="3",
            url="https://example.com/3",
            company="USOnlyCo",
            title="Data Scientist",
            location="Remote (US Only)",
            is_remote=True,
            description="Python and SQL.",
        ),
        NormalizedJob(
            source="arbeitnow",
            external_id="4",
            url="https://example.com/4",
            company="ScamCo",
            title="Data Analyst",
            location="Remote - Worldwide",
            is_remote=True,
            description="Telegram interview with upfront equipment fee.",
        ),
    ]
    upsert_jobs(jobs, db_path=db_path, now=now)

    res = filter_and_prerank(
        db_path=db_path,
        profile_path=str(profile_path),
        top_k=3,
        local_quota=1,
        path_c_quota=1,
        max_per_company=2,
        now=now,
        use_embeddings=False,
    )
    assert res["scanned"] == 5
    assert res["eligible"] == 3
    assert res["discarded"] == 2
    assert res["shortlisted"] == 3

    with sqlite3.connect(db_path) as conn:
        shortlisted = {
            r[0]
            for r in conn.execute("SELECT external_id FROM jobs WHERE shortlisted = 1").fetchall()
        }
        discarded_score = conn.execute(
            "SELECT prerank_score FROM jobs WHERE external_id = '3'"
        ).fetchone()[0]
    assert shortlisted == {"1", "2", "spar"}
    assert discarded_score is None

    # Second run sees 0 unseen jobs.
    res_again = filter_and_prerank(
        db_path=db_path,
        profile_path=str(profile_path),
        top_k=3,
        now=now,
        use_embeddings=False,
    )
    assert res_again["scanned"] == 0

    embed = format_preview_embed(res["top10"], res)
    assert len(embed["description"]) <= 4096
    assert res["top10"][0]["title"] in embed["description"]


def test_app_exposes_run_prerank():
    from services.job_agent import app as app_module

    assert hasattr(app_module, "run_prerank")
