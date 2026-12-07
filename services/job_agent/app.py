import json
import logging
import os
import sys
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

app = modal.App("job-radar")
job_volume = modal.Volume.from_name("job-radar-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("httpx", "pydantic", "pypdf", "fastapi[standard]", "pynacl")
    .add_local_dir("services", remote_path="/root/services")
    .add_local_dir("config", remote_path="/root/config", ignore=["profile.json"])
)


def download_minilm() -> None:
    """Bake all-MiniLM-L6-v2 weights into the CPU prerank image."""
    from sentence_transformers import SentenceTransformer

    SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


prerank_image = (
    modal.Image.debian_slim(python_version="3.11")
    .env({"HF_HOME": "/root/.cache/huggingface"})
    .pip_install("httpx", "pydantic")
    .pip_install(
        "torch",
        index_url="https://download.pytorch.org/whl/cpu",
        extra_index_url="https://pypi.org/simple",
    )
    .pip_install("sentence-transformers")
    .run_function(download_minilm)
    .add_local_dir("services", remote_path="/root/services")
    .add_local_dir("config", remote_path="/root/config", ignore=["profile.json"])
)


def _resolve_config_file(root: Path, explicit: Path | None, filename: str, example_name: str) -> Path:
    if explicit is not None:
        return explicit
    primary = root / "config" / filename
    if primary.is_file():
        return primary
    return root / "config" / example_name


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("discord-secrets")],
)
def ping_discord():
    sys.path.insert(0, "/root")
    from services.job_agent.discord_client import send_discord_message

    send_discord_message(
        bot_token=os.environ["DISCORD_BOT_TOKEN"],
        channel_id=os.environ["DISCORD_ALERTS_CHANNEL_ID"],
        content="Job Radar connected",
    )
    print("Message sent!")


def collect_and_store(
    db_path: str = "./data/job_agent.db",
    watchlist_path: Path | None = None,
    sources_path: Path | None = None,
    path_c_path: Path | None = None,
) -> dict[str, int]:
    """Fetch jobs from watchlist ATS boards, configured remote boards, RSS feeds, and Path C fellowships."""
    root = next((p for p in Path(__file__).resolve().parents if (p / "config").is_dir()), Path("/root"))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    import httpx

    from services.job_agent.db import init_db, record_company_polls, upsert_jobs
    from services.job_agent.schemas import NormalizedJob
    from services.job_agent.sources import USER_AGENT
    from services.job_agent.sources.ashby import fetch_ashby
    from services.job_agent.sources.greenhouse import fetch_greenhouse
    from services.job_agent.sources.lever import fetch_lever
    from services.job_agent.sources.workable import fetch_workable
    from services.job_agent.sources.remote_boards import (
        fetch_arbeitnow,
        fetch_jobicy,
        fetch_remotive,
        fetch_rss_feed,
        load_path_c_programs,
    )

    ats_fetchers = {
        "greenhouse": fetch_greenhouse,
        "lever": fetch_lever,
        "ashby": fetch_ashby,
        "workable": fetch_workable,
    }

    init_db(db_path)
    wl_path = _resolve_config_file(root, watchlist_path, "watchlist.json", "watchlist.example.json")
    src_path = _resolve_config_file(root, sources_path, "sources.json", "sources.example.json")
    pc_path = _resolve_config_file(root, path_c_path, "path_c_programs.json", "path_c_programs.example.json")

    watchlist: list[dict] = json.loads(wl_path.read_text(encoding="utf-8")) if wl_path.is_file() else []
    sources_cfg: dict = (
        json.loads(src_path.read_text(encoding="utf-8"))
        if src_path.is_file()
        else {
            "remotive": {"enabled": True, "categories": ["data", "ai-ml"]},
            "jobicy": {"enabled": True, "tags": ["data-science", "python"], "count": 50},
            "arbeitnow": {"enabled": True},
            "rss_feeds": [],
            "path_c_programs": {"enabled": True},
        }
    )

    all_jobs: list[NormalizedJob] = []
    polled_companies: list[dict] = []
    errors = 0

    with httpx.Client(
        timeout=10.0,
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
    ) as client:
        for company in watchlist:
            fetcher = ats_fetchers.get(company["ats_type"])
            if fetcher is None:
                logger.warning("Unknown ats_type %r for %s", company["ats_type"], company["name"])
                errors += 1
                continue
            try:
                all_jobs.extend(fetcher(company["slug"], company["name"], client=client))
                polled_companies.append(company)
            except Exception as exc:
                logger.warning("Failed fetching %s (%s): %s", company["name"], company["ats_type"], exc)
                errors += 1

        remotive_cfg = sources_cfg.get("remotive") or {}
        if remotive_cfg.get("enabled", True):
            try:
                cats = tuple(remotive_cfg.get("categories") or ("data", "ai-ml"))
                all_jobs.extend(fetch_remotive(client=client, categories=cats))
            except Exception as exc:
                logger.warning("Failed fetching remotive: %s", exc)
                errors += 1

        jobicy_cfg = sources_cfg.get("jobicy") or {}
        if jobicy_cfg.get("enabled", True):
            try:
                tags = tuple(jobicy_cfg.get("tags") or ("data-science", "python"))
                cnt = int(jobicy_cfg.get("count", 50))
                all_jobs.extend(fetch_jobicy(client=client, tags=tags, count=cnt))
            except Exception as exc:
                logger.warning("Failed fetching jobicy: %s", exc)
                errors += 1

        arbeitnow_cfg = sources_cfg.get("arbeitnow") or {}
        if arbeitnow_cfg.get("enabled", True):
            try:
                all_jobs.extend(fetch_arbeitnow(client=client))
            except Exception as exc:
                logger.warning("Failed fetching arbeitnow: %s", exc)
                errors += 1

        for feed in sources_cfg.get("rss_feeds") or []:
            if not isinstance(feed, dict) or not feed.get("enabled", True):
                continue
            feed_url = str(feed.get("url") or "").strip()
            feed_name = str(feed.get("name") or "rss_feed").strip()
            if not feed_url:
                continue
            try:
                all_jobs.extend(
                    fetch_rss_feed(
                        feed_url,
                        source=feed_name,
                        default_location=str(feed.get("default_location") or ""),
                        client=client,
                    )
                )
            except Exception as exc:
                logger.warning("Failed fetching RSS feed %s: %s", feed_name, exc)
                errors += 1

    path_c_cfg = sources_cfg.get("path_c_programs") or {}
    if path_c_cfg.get("enabled", True) and pc_path.is_file():
        try:
            all_jobs.extend(load_path_c_programs(pc_path))
        except Exception as exc:
            logger.warning("Failed loading %s: %s", pc_path.name, exc)
            errors += 1

    stats = upsert_jobs(all_jobs, db_path=db_path)
    record_company_polls(polled_companies, db_path=db_path)
    return {**stats, "errors": errors}


@app.function(
    image=image,
    volumes={"/data": job_volume},
    secrets=[modal.Secret.from_name("discord-secrets")],
    schedule=modal.Cron("0 */6 * * *"),
    timeout=600,
)
def run_sourcing() -> dict[str, int]:
    """Scheduled CPU-only sourcing run persisting SQLite state on job-radar-vol."""
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from services.job_agent.discord_client import send_discord_message

    stats = collect_and_store("/data/job_agent.db")
    job_volume.commit()

    summary = (
        "[job-radar] sourcing complete\n"
        f"fetched {stats['fetched']}, new {stats['new']}, "
        f"reposts {stats['reposts']}, errors {stats['errors']}"
    )
    send_discord_message(
        bot_token=os.environ["DISCORD_BOT_TOKEN"],
        channel_id=os.environ["DISCORD_ALERTS_CHANNEL_ID"],
        content=summary,
    )
    return stats


@app.function(
    image=prerank_image,
    volumes={"/data": job_volume},
    secrets=[modal.Secret.from_name("discord-secrets")],
    schedule=modal.Cron("30 4 * * *"),
    timeout=600,
)
def run_prerank() -> dict[str, int]:
    """CPU-only Stage 2 rule filter and MiniLM pre-ranker."""
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from services.job_agent.discord_client import send_discord_message
    from services.job_agent.filters.prerank import filter_and_prerank, format_preview_embed

    result = filter_and_prerank(
        db_path="/data/job_agent.db",
        profile_path="/data/profile.json",
        top_k=40,
    )
    job_volume.commit()

    if result["top10"]:
        embed = format_preview_embed(result["top10"], result)
        send_discord_message(
            bot_token=os.environ["DISCORD_BOT_TOKEN"],
            channel_id=os.environ["DISCORD_ALERTS_CHANNEL_ID"],
            embeds=[embed],
        )

    return {
        "scanned": result["scanned"],
        "eligible": result["eligible"],
        "discarded": result["discarded"],
        "shortlisted": result["shortlisted"],
    }


@app.function(
    image=image,
    volumes={"/data": job_volume},
    secrets=[
        modal.Secret.from_name("discord-secrets"),
        modal.Secret.from_name("private-llm-secret"),
        modal.Secret.from_name("private-llm-url"),
    ],
    timeout=300,
)
def sync_profile(force: bool = False) -> dict:
    """Read newest !profile message in #chat/#alerts (resume + GitHub + portfolio) and version profile.json."""
    import asyncio

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from services.job_agent.profile_sync import sync_profile_from_discord

    result = asyncio.run(
        sync_profile_from_discord(
            profile_path="/data/profile.json",
            force=force,
            on_saved=job_volume.commit.aio,
        )
    )
    print(f"Profile sync result: {json.dumps(result)}")
    return result


@app.function(
    image=image,
    volumes={"/data": job_volume},
    secrets=[
        modal.Secret.from_name("discord-secrets"),
        modal.Secret.from_name("comp-baseline-secrets"),
        modal.Secret.from_name("private-llm-secret"),
        modal.Secret.from_name("private-llm-url"),
    ],
    schedule=modal.Cron("0 5 * * *"),
    timeout=900,
)
def run_daily_batch() -> dict:
    """CPU-only Stage 5 daily scoring, comp routing, grounded drafting, and Discord digest."""
    import asyncio

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from services.job_agent.pipeline import run_daily_pipeline
    from services.job_agent.profile_sync import sync_profile_from_discord

    async def _run() -> dict:
        try:
            sync_res = await sync_profile_from_discord(
                profile_path="/data/profile.json",
                force=False,
                on_saved=job_volume.commit.aio,
            )
            if sync_res.get("updated"):
                print(f"Profile synced before daily batch: v{sync_res.get('profile_version')}")
        except Exception as exc:
            logger.warning("Pre-batch profile sync skipped due to error: %s", exc)

        return await run_daily_pipeline(
            db_path="/data/job_agent.db",
            profile_path="/data/profile.json",
            on_db_saved=job_volume.commit.aio,
        )

    telemetry = asyncio.run(_run())
    print(f"Daily batch telemetry: {json.dumps(telemetry)}")
    return telemetry


@app.function(
    image=image,
    volumes={"/data": job_volume},
    secrets=[
        modal.Secret.from_name("discord-secrets"),
        modal.Secret.from_name("private-llm-secret"),
        modal.Secret.from_name("private-llm-url"),
    ],
    timeout=300,
)
def handle_button_action(action: str, job_id: int, interaction_token: str) -> dict:
    """Async Modal worker for Discord button clicks: reloads volume, updates DB/JSONL, posts #outreach."""
    import asyncio

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from services.job_agent.discord_bot.webhook import execute_button_action

    job_volume.reload()
    return asyncio.run(
        execute_button_action(
            action,
            job_id,
            interaction_token,
            db_path="/data/job_agent.db",
            feedback_path="/data/feedback_evals.jsonl",
            profile_path="/data/profile.json",
            on_saved=job_volume.commit,
        )
    )


@app.function(
    image=image,
    volumes={"/data": job_volume},
    secrets=[
        modal.Secret.from_name("discord-secrets"),
        modal.Secret.from_name("private-llm-secret"),
        modal.Secret.from_name("private-llm-url"),
    ],
    timeout=300,
)
def handle_slash_command(
    command_name: str,
    options: dict,
    channel_id: str,
    interaction_token: str,
) -> dict:
    """Async Modal worker for Discord slash commands (/ask, /jobs, /stats, /profile)."""
    import asyncio

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from services.job_agent.discord_bot.chat_assistant import execute_slash_command

    job_volume.reload()
    return asyncio.run(
        execute_slash_command(
            command_name,
            options,
            channel_id,
            interaction_token,
            db_path="/data/job_agent.db",
            profile_path="/data/profile.json",
            on_saved=job_volume.commit.aio,
        )
    )


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("discord-secrets")],
)
def register_commands() -> dict:
    """Register /ask, /jobs, /stats, and /profile Discord slash commands."""
    import asyncio

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from services.job_agent.discord_bot.chat_assistant import register_discord_commands

    res = asyncio.run(register_discord_commands())
    print(f"Registered Discord commands: {json.dumps(res)}")
    return res


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("discord-secrets")],
    scaledown_window=10,
)
@modal.asgi_app()
def discord_webhook():
    """Verified Discord Interactions webhook (PING, /ask|/jobs|/stats|/profile, and button clicks)."""
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from services.job_agent.discord_bot.webhook import create_webhook_app

    return create_webhook_app(
        spawn_action=lambda action, job_id, token: handle_button_action.spawn.aio(action, job_id, token),
        spawn_command=lambda name, opts, chan, tok: handle_slash_command.spawn.aio(name, opts, chan, tok),
    )


@app.function(
    image=image,
    volumes={"/data": job_volume},
    secrets=[
        modal.Secret.from_name("mcp-secrets"),
        modal.Secret.from_name("comp-baseline-secrets"),
        modal.Secret.from_name("private-llm-secret"),
        modal.Secret.from_name("private-llm-url"),
    ],
    scaledown_window=60,
    timeout=300,
)
@modal.asgi_app()
def mcp_endpoint():
    """Remote Streamable HTTP MCP endpoint backed by Modal Volume SQLite state."""
    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from services.job_agent.mcp_server import JobAgentMCPServer, MCPConfig, create_mcp_http_app

    cfg = MCPConfig.from_env_and_args(
        db="/data/job_agent.db",
        profile="/data/profile.json",
        watchlist="/root/config/watchlist.example.json",
        sources="/root/config/sources.example.json",
        path_c="/root/config/path_c_programs.example.json",
        cv_dir="/data/cv_exports",
        feedback="/data/feedback_evals.jsonl",
    )
    return create_mcp_http_app(
        JobAgentMCPServer(cfg),
        on_before_call=job_volume.reload.aio,
        on_after_mutate=job_volume.commit.aio,
    )


@app.function(
    image=image,
    volumes={"/data": job_volume},
    secrets=[modal.Secret.from_name("discord-secrets")],
    schedule=modal.Cron("0 17 * * *"),
    timeout=300,
)
def run_outreach_crm_cron() -> dict[str, int]:
    """Daily outreach reminder cron (Day 5 follow-up, Day 12 final check-in & close)."""
    import asyncio

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from services.job_agent.agents.outreach_crm import run_outreach_reminders

    job_volume.reload()
    stats = asyncio.run(run_outreach_reminders(db_path="/data/job_agent.db"))
    job_volume.commit()
    print(f"Outreach CRM reminders: {json.dumps(stats)}")
    return stats


@app.function(
    image=image,
    volumes={"/data": job_volume},
    secrets=[
        modal.Secret.from_name("discord-secrets"),
        modal.Secret.from_name("private-llm-secret"),
        modal.Secret.from_name("private-llm-url"),
    ],
    schedule=modal.Cron("0 17 * * 0"),
    timeout=600,
)
def run_sunday_growth() -> dict:
    """Weekly Sunday Growth & Gap review calling private-llm once and posting to #growth."""
    import asyncio

    if "/root" not in sys.path:
        sys.path.insert(0, "/root")
    from services.job_agent.agents.growth_agent import run_weekly_growth_review

    job_volume.reload()
    result = asyncio.run(
        run_weekly_growth_review(
            db_path="/data/job_agent.db",
            profile_path="/data/profile.json",
        )
    )
    print(f"Sunday growth review: {json.dumps(result)}")
    return result
