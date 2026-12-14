from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.job_agent.db import get_db_overview_stats, init_db, upsert_jobs
from services.job_agent.schemas import NormalizedJob
from services.job_agent.sources.ashby import parse_ashby
from services.job_agent.sources.greenhouse import parse_greenhouse
from services.job_agent.sources.lever import parse_lever
from services.job_agent.sources.workable import parse_workable
from services.job_agent.sources.remote_boards import (
    fetch_remotive,
    load_path_c_programs,
    parse_arbeitnow,
    parse_jobicy,
    parse_remotive,
    parse_rss_feed,
)


def test_greenhouse_parser():
    sample = {
        "jobs": [
            {
                "id": 101,
                "title": "Senior Data Engineer (Remote)",
                "absolute_url": "https://boards.greenhouse.io/acme/jobs/101",
                "location": {"name": "Remote - US"},
                "content": "<p>Build pipelines &amp; telemetry.</p>",
                "updated_at": "2026-12-01T10:00:00Z",
            }
        ]
    }
    jobs = parse_greenhouse(sample, "Acme")
    assert len(jobs) == 1
    assert jobs[0].source == "greenhouse"
    assert jobs[0].external_id == "101"
    assert jobs[0].is_remote is True
    assert "&amp;" not in jobs[0].description
    assert "Build pipelines" in jobs[0].description


def test_lever_parser():
    sample = [
        {
            "id": "lev-99",
            "text": "ML Platform Engineer",
            "hostedUrl": "https://jobs.lever.co/acme/lev-99",
            "categories": {"location": "London, UK"},
            "workplaceType": "remote",
            "descriptionPlain": "Operate inference clusters.",
            "salaryRange": {"currency": "GBP", "min": 90000, "max": 120000},
            "createdAt": 1700000000000,
        }
    ]
    jobs = parse_lever(sample, "Acme")
    assert len(jobs) == 1
    assert jobs[0].source == "lever"
    assert jobs[0].location == "London, UK"
    assert jobs[0].is_remote is True
    assert jobs[0].raw_salary_text == "GBP 90000-120000"
    assert jobs[0].published_at is not None


def test_ashby_parser():
    sample = {
        "jobs": [
            {
                "id": "ash-42",
                "title": "Applied AI Engineer",
                "jobUrl": "https://jobs.ashbyhq.com/acme/ash-42",
                "location": "San Francisco, CA",
                "isRemote": False,
                "descriptionPlain": "Ship production agents.",
                "publishedAt": "2026-12-02T12:00:00Z",
                "compensation": {"compensationTierSummary": "$190K - $240K"},
            }
        ]
    }
    jobs = parse_ashby(sample, "Acme")
    assert len(jobs) == 1
    assert jobs[0].source == "ashby"
    assert jobs[0].raw_salary_text == "$190K - $240K"
    assert jobs[0].is_remote is False


def test_workable_parser():
    sample = {
        "jobs": [
            {
                "title": "Data Analyst",
                "shortcode": "ABC123",
                "url": "https://apply.workable.com/j/ABC123",
                "city": "Lagos",
                "state": "Lagos",
                "country": "Nigeria",
                "telecommuting": False,
                "description": "<p>Analyze credit &amp; risk data.</p>",
                "published_on": "2026-12-03",
            }
        ]
    }
    jobs = parse_workable(sample, "Kuda")
    assert len(jobs) == 1
    assert jobs[0].source == "workable"
    assert jobs[0].external_id == "ABC123"
    assert jobs[0].location == "Lagos, Nigeria"
    assert jobs[0].is_remote is False
    assert jobs[0].description == "Analyze credit & risk data."
    assert jobs[0].published_at == "2026-12-03"


def test_remote_boards_parsers():
    remotive = {
        "jobs": [
            {
                "id": 777,
                "url": "https://remotive.com/remote-jobs/data/777",
                "title": "Analytics Engineer",
                "company_name": "DataCo",
                "candidate_required_location": "Worldwide",
                "salary": "$130k",
                "publication_date": "2026-12-01T00:00:00",
                "description": "dbt + SQL",
            }
        ]
    }
    arbeitnow = {
        "data": [
            {
                "slug": "ml-ops-berlin-1",
                "url": "https://www.arbeitnow.com/jobs/ml-ops-berlin-1",
                "title": "MLOps Engineer",
                "company_name": "EuroTech",
                "location": "Berlin, Germany",
                "remote": False,
                "description": "Kubernetes + PyTorch",
                "created_at": 1700000000,
            }
        ]
    }
    r_jobs = parse_remotive(remotive)
    a_jobs = parse_arbeitnow(arbeitnow)
    assert len(r_jobs) == 1 and r_jobs[0].source == "remotive" and r_jobs[0].is_remote is True
    assert len(a_jobs) == 1 and a_jobs[0].source == "arbeitnow" and a_jobs[0].external_id == "ml-ops-berlin-1"

    jobicy = {
        "jobs": [
            {
                "id": 991,
                "url": "https://jobicy.com/jobs/991",
                "jobTitle": "Junior ML Engineer",
                "companyName": "WorldAI",
                "jobGeo": "Anywhere",
                "jobDescription": "<p>Build <b>RAG</b> pipelines.</p>",
                "pubDate": "2026-12-04T00:00:00Z",
                "salaryCurrency": "USD",
                "salaryMin": 40000,
                "salaryMax": 55000,
                "salaryPeriod": "annual",
            }
        ]
    }
    j_jobs = parse_jobicy(jobicy)
    assert len(j_jobs) == 1
    assert j_jobs[0].source == "jobicy"
    assert j_jobs[0].raw_salary_text == "USD 40000-55000/annual"
    assert "<b>" not in j_jobs[0].description

    import httpx

    def _remotive_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "jobs": [
                    {
                        "id": 777,
                        "url": "https://remotive.com/remote-jobs/data/777",
                        "title": "Analytics Engineer",
                        "company_name": "DataCo",
                        "candidate_required_location": "Worldwide",
                    }
                ]
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_remotive_handler)) as hc:
        deduped = fetch_remotive(client=hc)
    assert len(deduped) == 1


def test_generic_rss_parser():
    sample_rss = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>Telemetry Data Analyst at ExampleGrid</title>
        <link>https://jobs.example.org/1001/cbm.html</link>
        <guid>https://jobs.example.org/1001/cbm.html</guid>
        <pubDate>Fri, 04 Dec 2026 09:38:32 +0100</pubDate>
        <description>&lt;p&gt;ExampleGrid is hiring&mdash;apply today. The position is located in Manchester. Salary: GBP 42,000/year.&lt;/p&gt;</description>
      </item>
      <item>
        <title>Graduate Data Analyst (Remote) at CloudOps</title>
        <link>https://jobs.example.org/grad-data-analyst</link>
        <pubDate>Sat, 5 Dec 2026 22:52:45 GMT</pubDate>
        <description>Work remotely supporting telemetry analytics.</description>
      </item>
    </channel></rss>"""

    jobs = parse_rss_feed(sample_rss, source="regional_rss", default_location="United Kingdom")
    assert len(jobs) == 2
    assert jobs[0].source == "regional_rss"
    assert jobs[0].title == "Telemetry Data Analyst"
    assert jobs[0].company == "ExampleGrid"
    assert jobs[0].location == "Manchester, United Kingdom"
    assert jobs[0].raw_salary_text == "GBP 42,000/year"
    assert jobs[0].is_remote is False
    assert jobs[0].published_at == "2026-12-04T08:38:32+00:00"

    assert jobs[1].title == "Graduate Data Analyst (Remote)"
    assert jobs[1].company == "CloudOps"
    assert jobs[1].location == "United Kingdom"
    assert jobs[1].is_remote is True


def test_dedup_same_job_twice_and_overview_stats(tmp_path: Path):
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)

    job = NormalizedJob(
        source="greenhouse",
        external_id="gh-1",
        url="https://boards.greenhouse.io/acme/jobs/1",
        company="Acme",
        title="Data Engineer",
        location="London, UK",
        description="Python and SQL",
    )

    t1 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    t2 = t1 + timedelta(hours=6)

    first = upsert_jobs([job], db_path=db_path, now=t1)
    second = upsert_jobs([job], db_path=db_path, now=t2)

    assert first == {"fetched": 1, "new": 1, "updated": 0, "reposts": 0}
    assert second == {"fetched": 1, "new": 0, "updated": 1, "reposts": 0}

    with sqlite3.connect(db_path) as conn:
        journal = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        count = conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        snap = conn.execute(
            "SELECT times_seen, repost_count, last_seen_at FROM job_snapshots"
        ).fetchone()

    assert journal.lower() == "delete"
    assert count == 1
    assert snap == (2, 0, t2.isoformat())

    stats = get_db_overview_stats(db_path, now=t2, local_locations=["London", "UK"])
    assert stats["total_jobs"] == 1
    assert stats["local_jobs"] == 1


def test_repost_detection_after_14_days(tmp_path: Path):
    db_path = str(tmp_path / "jobs.db")
    init_db(db_path)

    base_t = datetime(2026, 11, 1, 0, 0, tzinfo=timezone.utc)
    job_v1 = NormalizedJob(
        source="greenhouse",
        external_id="1001",
        url="https://example.com/1001",
        company="  Acme Corp ",
        title="ML Engineer",
        description="v1",
    )
    job_v2_early = job_v1.model_copy(update={"external_id": "1002", "url": "https://example.com/1002"})
    job_v3_repost = job_v1.model_copy(update={"external_id": "1003", "url": "https://example.com/1003"})
    job_v4_repost = job_v1.model_copy(update={"external_id": "1004", "url": "https://example.com/1004"})

    upsert_jobs([job_v1], db_path=db_path, now=base_t)
    early = upsert_jobs([job_v2_early], db_path=db_path, now=base_t + timedelta(days=5))
    repost_1 = upsert_jobs([job_v3_repost], db_path=db_path, now=base_t + timedelta(days=15))
    repost_2 = upsert_jobs([job_v4_repost], db_path=db_path, now=base_t + timedelta(days=30))

    assert early["reposts"] == 0
    assert repost_1["reposts"] == 1
    assert repost_2["reposts"] == 1

    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT j.external_id, s.repost_count
            FROM jobs j JOIN job_snapshots s ON j.id = s.job_id
            ORDER BY j.id
            """
        ).fetchall()

    assert rows == [("1001", 0), ("1002", 0), ("1003", 1), ("1004", 2)]


def test_watchlist_and_path_c_example_templates():
    watchlist = json.loads((ROOT / "config" / "watchlist.example.json").read_text(encoding="utf-8"))
    assert len(watchlist) >= 10
    valid_ats = {"greenhouse", "lever", "ashby", "workable"}
    for entry in watchlist:
        assert entry["slug"]
        assert entry["name"]
        assert entry["ats_type"] in valid_ats

    from services.job_agent.filters.rules import TargetingConfig, apply_rules

    profile = json.loads((ROOT / "config" / "profile.example.json").read_text(encoding="utf-8"))
    cfg = TargetingConfig.from_profile(profile)
    programs = load_path_c_programs(ROOT / "config" / "path_c_programs.example.json")
    assert len(programs) >= 5
    for prog in programs:
        assert prog.source == "path_c_fellowship"
        res = apply_rules(
            title=prog.title,
            location=prog.location,
            description=prog.description,
            is_remote=prog.is_remote,
            config=cfg,
        )
        assert res.eligible is True, f"{prog.external_id} blocked by {res.rule_flags}"


def test_app_imports_cleanly():
    from services.job_agent import app as app_module

    assert hasattr(app_module, "ping_discord")
    assert hasattr(app_module, "run_sourcing")
    assert hasattr(app_module, "collect_and_store")
    assert hasattr(app_module, "mcp_endpoint")


def test_new_ats_and_remote_board_parsers():
    from services.job_agent.sources.personio import parse_personio
    from services.job_agent.sources.remote_boards import (
        parse_himalayas,
        parse_hn_hiring,
        parse_jooble,
        parse_jsearch,
        parse_remoteok,
        parse_weworkremotely_rss,
        parse_workingnomads,
    )
    from services.job_agent.sources.smartrecruiters import parse_smartrecruiters
    from services.job_agent.sources.teamtailor import parse_teamtailor_rss

    sr_jobs = parse_smartrecruiters(
        [
            {
                "id": "sr-1",
                "name": "Junior Data Scientist",
                "location": {"fullLocation": "London, United Kingdom", "remote": False},
                "releasedDate": "2026-12-10T10:00:00Z",
                "jobAd": {"sections": {"jobDescription": {"text": "<p>Python &amp; SQL</p>"}}},
            }
        ],
        "Wise",
        slug="Wise",
    )
    assert len(sr_jobs) == 1
    assert sr_jobs[0].source == "smartrecruiters"
    assert sr_jobs[0].url == "https://jobs.smartrecruiters.com/Wise/sr-1"
    assert "Python & SQL" in sr_jobs[0].description

    p_xml = b"""<workzag-jobs><position>
      <id>101</id><name>ML Engineer</name><office>Berlin</office>
      <additionalOffices><office>Remote</office></additionalOffices>
      <jobDescriptionCombined><![CDATA[<p>PyTorch and RAG.</p>]]></jobDescriptionCombined>
      <createdAt>2026-12-09T08:00:00+00:00</createdAt>
      <applyUrl>https://acme.jobs.personio.de/job/101</applyUrl>
    </position></workzag-jobs>"""
    p_jobs = parse_personio(p_xml, "Acme", slug="acme")
    assert len(p_jobs) == 1 and p_jobs[0].source == "personio" and p_jobs[0].is_remote is True

    tt_xml = b"""<rss version="2.0" xmlns:tt="https://teamtailor.com/locations"><channel><item>
      <title>AI Scientist</title><link>https://modulai.teamtailor.com/jobs/1</link>
      <guid>tt-1</guid><remoteStatus>fully</remoteStatus>
      <description>&lt;p&gt;Build ML systems.&lt;/p&gt;</description>
      <tt:locations><tt:location><tt:city>Stockholm</tt:city><tt:country>Sweden</tt:country></tt:location></tt:locations>
    </item></channel></rss>"""
    tt_jobs = parse_teamtailor_rss(tt_xml, "Modulai")
    assert len(tt_jobs) == 1 and tt_jobs[0].source == "teamtailor" and tt_jobs[0].is_remote is True

    him_jobs = parse_himalayas(
        {
            "jobs": [
                {
                    "title": "Data Scientist",
                    "companyName": "WorldCo",
                    "applicationLink": "https://himalayas.app/jobs/1",
                    "locationRestrictions": [],
                    "minSalary": 80000,
                    "maxSalary": 100000,
                    "currency": "USD",
                    "salaryPeriod": "annual",
                    "pubDate": "1796908129",
                    "excerpt": "Python ML",
                }
            ]
        }
    )
    assert len(him_jobs) == 1 and him_jobs[0].location == "Remote - Worldwide"
    assert him_jobs[0].raw_salary_text == "USD 80000-100000/annual"

    rok_jobs = parse_remoteok(
        [
            {"legal": "Terms"},
            {"id": "55", "position": "ML Engineer", "company": "OkCo", "url": "https://remoteok.com/55", "location": "", "salary_min": 90000, "salary_max": 120000},
        ]
    )
    assert len(rok_jobs) == 1 and rok_jobs[0].location == "Remote - Worldwide"

    wn_jobs = parse_workingnomads(
        [{"url": "https://wn.com/1", "title": "Data Engineer", "company_name": "NomadCo", "location": "Anywhere", "description": "<p>SQL</p>"}]
    )
    assert len(wn_jobs) == 1 and wn_jobs[0].location == "Remote - Worldwide"

    wwr_xml = b"""<rss version="2.0"><channel><item>
      <title>Acme: Junior ML Engineer</title><link>https://weworkremotely.com/jobs/1</link>
      <region>Anywhere in the World</region><category>Programming</category>
      <description>&lt;p&gt;PyTorch and FastAPI.&lt;/p&gt;</description>
    </item></channel></rss>"""
    wwr_jobs = parse_weworkremotely_rss(wwr_xml)
    assert len(wwr_jobs) == 1 and wwr_jobs[0].company == "Acme" and "PyTorch and FastAPI." in wwr_jobs[0].description

    hn_jobs = parse_hn_hiring(
        {"children": [{"id": 999, "created_at": "2026-12-01T16:00:00Z", "text": "AcmeAI | Junior ML Engineer | Remote (Worldwide) | $120k<p>Build RAG evals.</p>"}]}
    )
    assert len(hn_jobs) == 1 and hn_jobs[0].company == "AcmeAI" and hn_jobs[0].is_remote is True

    js_jobs = parse_jsearch({"data": [{"job_id": "js1", "job_title": "Data Scientist", "employer_name": "JCo", "job_apply_link": "https://ex.com/j", "job_is_remote": True, "job_description": "Python"}]})
    jb_jobs = parse_jooble({"jobs": [{"id": "jb1", "title": "Data Analyst", "company": "BCo", "location": "Remote", "link": "https://ex.com/b", "snippet": "SQL"}]})
    assert len(js_jobs) == 1 and len(jb_jobs) == 1
