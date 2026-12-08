from __future__ import annotations

import inspect
import json
import os
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping

import httpx

from services.job_agent.agents.comp_router import (
    ROUTE_AUTO_DISCARD,
    ROUTE_PATH_A,
    ROUTE_PATH_B,
    ROUTE_PATH_C,
    ROUTE_SKIP,
    ROUTE_STRETCH,
    ROUTE_UNDISCLOSED,
    fetch_fx_rates,
    load_comp_baseline,
    route_job,
)
from services.job_agent.agents.fit_agent import score_fit_batch
from services.job_agent.agents.tailor_agent import TailorResult, tailor_winners_batch
from services.job_agent.agents.trust_agent import score_trust_batch
from services.job_agent.db import (
    fetch_unprocessed_shortlisted,
    init_db,
    mark_posted_to_discord,
    save_evaluations_and_drafts,
)
from services.job_agent.discord_bot.digest import (
    build_digest_components,
    build_digest_embeds,
    format_alerts_telemetry,
    send_discord_embeds,
    send_discord_text,
)
from services.job_agent.schemas import FitExtraction
from services.private_llm.client import PrivateLLMClient

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-14B-Instruct-AWQ"

_TAILOR_PRIORITY = {
    ROUTE_PATH_A: 0,
    ROUTE_UNDISCLOSED: 1,
    ROUTE_PATH_B: 2,
    ROUTE_PATH_C: 3,
}


def _select_tailor_winners(
    candidates: list[tuple[dict[str, Any], FitExtraction | None, str]],
    max_tailor: int,
) -> list[tuple[dict[str, Any], FitExtraction | None]]:
    eligible: list[tuple[int, int, dict[str, Any], FitExtraction | None]] = []
    for job, fit, route in candidates:
        if fit is None:
            continue
        if route in (ROUTE_PATH_A, ROUTE_UNDISCLOSED) or (
            route in (ROUTE_PATH_B, ROUTE_PATH_C) and fit.fit_score >= 60
        ):
            eligible.append((_TAILOR_PRIORITY[route], -fit.fit_score, job, fit))
    eligible.sort(key=lambda t: (t[0], t[1], int(t[2]["id"])))
    return [(job, fit) for _, _, job, fit in eligible[:max_tailor]]


async def run_daily_pipeline(
    *,
    db_path: str = "./data/job_agent.db",
    profile_path: str = "./config/profile.json",
    model_id: str | None = None,
    max_jobs: int = 40,
    max_tailor: int = 8,
    max_cards: int = 10,
    llm_client: PrivateLLMClient | None = None,
    fx_client: httpx.AsyncClient | None = None,
    discord_client: httpx.AsyncClient | None = None,
    env: Mapping[str, str] | None = None,
    on_db_saved: Callable[[], Awaitable[None] | None] | None = None,
    post_to_discord: bool = True,
    delay_seconds: float = 0.5,
) -> dict[str, Any]:
    """Execute Stage 5 scoring, deterministic comp routing, grounded drafting, and optional Discord delivery."""
    src_env = env if env is not None else os.environ
    resolved_model = (
        model_id
        or src_env.get("PRIVATE_LLM_MODEL")
        or src_env.get("OPENAI_MODEL")
        or DEFAULT_MODEL_ID
    ).strip()

    init_db(db_path)
    profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    local_locations = [
        str(x) for x in ((profile.get("work_authorization") or {}).get("local_locations") or [])
    ]
    baseline = load_comp_baseline(src_env, optional=True)

    jobs = fetch_unprocessed_shortlisted(db_path=db_path, limit=max_jobs)
    telemetry: dict[str, Any] = {
        "shortlisted": len(jobs),
        "dropped_low_trust": 0,
        "apply_path_a": 0,
        "apply_undisclosed": 0,
        "path_b": 0,
        "path_c": 0,
        "stretch": 0,
        "skip": 0,
        "tailored": 0,
        "posted_cards": 0,
        "gpu_wall_seconds": 0.0,
        "grounding_failures": 0,
        "dropped_bullets": 0,
    }

    if not jobs:
        if post_to_discord:
            await send_discord_text(
                bot_token=src_env["DISCORD_BOT_TOKEN"],
                channel_id=src_env["DISCORD_ALERTS_CHANNEL_ID"],
                content=format_alerts_telemetry(telemetry),
                client=discord_client,
            )
        return telemetry

    fx_rates = await fetch_fx_rates(client=fx_client)

    owns_llm = llm_client is None
    client = llm_client or PrivateLLMClient(
        base_url=src_env.get("PRIVATE_LLM_URL") or src_env.get("OPENAI_BASE_URL"),
        api_key=src_env.get("PRIVATE_LLM_API_KEY") or src_env.get("OPENAI_API_KEY"),
        max_concurrency=8,
    )

    records: list[dict[str, Any]] = []
    try:
        gpu_t0 = time.perf_counter()

        trust_results = await score_trust_batch(jobs, client, resolved_model)

        fit_candidates: list[dict[str, Any]] = []
        fit_indices: list[int] = []
        for idx, (job, trust) in enumerate(zip(jobs, trust_results)):
            if trust is not None and trust.trust_score >= 40:
                fit_candidates.append(job)
                fit_indices.append(idx)

        fit_by_idx: dict[int, FitExtraction | None] = {}
        if fit_candidates:
            fit_list = await score_fit_batch(fit_candidates, profile, client, resolved_model)
            for idx, fit in zip(fit_indices, fit_list):
                fit_by_idx[idx] = fit

        routed_rows: list[tuple[dict[str, Any], Any, FitExtraction | None, Any]] = []
        tailor_pool: list[tuple[dict[str, Any], FitExtraction | None, str]] = []
        for idx, (job, trust) in enumerate(zip(jobs, trust_results)):
            if trust is None:
                continue  # Leave processed_at NULL so transient LLM errors retry next run.
            if trust.trust_score >= 40 and fit_by_idx.get(idx) is None:
                continue

            fit = fit_by_idx.get(idx)
            routing = route_job(
                job,
                trust,
                fit,
                baseline,
                fx_rates,
                local_locations=local_locations,
            )
            routed_rows.append((job, trust, fit, routing))
            if routing.route in _TAILOR_PRIORITY:
                tailor_pool.append((job, fit, routing.route))

        winners = _select_tailor_winners(tailor_pool, max_tailor=max_tailor)
        drafts_by_job_id: dict[int, TailorResult] = {}
        if winners:
            tailor_results = await tailor_winners_batch(winners, profile, client, resolved_model)
            for (job, _), res in zip(winners, tailor_results):
                drafts_by_job_id[int(job["id"])] = res

        telemetry["gpu_wall_seconds"] = round(time.perf_counter() - gpu_t0, 2)
    finally:
        if owns_llm:
            await client.aclose()

    for job, trust, fit, routing in routed_rows:
        jid = int(job["id"])
        route = routing.route
        if route == ROUTE_AUTO_DISCARD:
            telemetry["dropped_low_trust"] += 1
        elif route == ROUTE_PATH_A:
            telemetry["apply_path_a"] += 1
        elif route == ROUTE_UNDISCLOSED:
            telemetry["apply_undisclosed"] += 1
        elif route == ROUTE_PATH_B:
            telemetry["path_b"] += 1
        elif route == ROUTE_PATH_C:
            telemetry["path_c"] += 1
        elif route == ROUTE_STRETCH:
            telemetry["stretch"] += 1
        elif route == ROUTE_SKIP:
            telemetry["skip"] += 1

        draft_dict: dict[str, Any] | None = None
        if jid in drafts_by_job_id:
            tr = drafts_by_job_id[jid]
            telemetry["tailored"] += 1
            if tr.grounding_failed:
                telemetry["grounding_failures"] += 1
            telemetry["dropped_bullets"] += tr.dropped_bullets
            draft_dict = {
                "bullets": [b.model_dump() for b in tr.bullets],
                "outreach_message": tr.outreach_message,
                "linkedin_search_query": tr.linkedin_search_query,
                "tailored_summary": tr.tailored_summary,
                "grounding_retries": tr.grounding_retries,
                "dropped_bullets": tr.dropped_bullets,
                "grounding_failed": tr.grounding_failed,
            }

        records.append(
            {
                "job_id": jid,
                "source": job.get("source"),
                "title": job.get("title"),
                "company": job.get("company"),
                "url": job.get("url"),
                "repost_count": job.get("repost_count", 0),
                "trust_score": trust.trust_score,
                "trust_category": trust.category,
                "caution_trust": routing.caution_trust,
                "red_flags": trust.red_flags,
                "fit_score": fit.fit_score if fit else None,
                "auth_tag": routing.auth_tag or (fit.auth_tag if fit else None),
                "route": route,
                "safe_comp_label": routing.safe_comp_label,
                "path_b_signals": routing.path_b_signals,
                "missing_skills": fit.missing_skills if fit else [],
                "rationale": fit.rationale if fit else trust.reasoning,
                "disclosed_salary_text": routing.disclosed_salary_text,
                "profile_version": int(profile.get("profile_version") or 1),
                "draft": draft_dict,
            }
        )

    save_evaluations_and_drafts(db_path=db_path, records=records)
    if on_db_saved is not None:
        res = on_db_saved()
        if inspect.isawaitable(res):
            await res

    embeds, posted_ids = build_digest_embeds(records, max_cards=max_cards)
    telemetry["posted_cards"] = len(embeds)

    if post_to_discord:
        bot_token = src_env["DISCORD_BOT_TOKEN"]
        if embeds:
            route_by_id = {int(r["job_id"]): str(r["route"]) for r in records}
            components_list = [
                build_digest_components(jid, route_by_id.get(jid, "")) for jid in posted_ids
            ]
            await send_discord_embeds(
                bot_token=bot_token,
                channel_id=src_env["DISCORD_DIGEST_CHANNEL_ID"],
                embeds=embeds,
                components_list=components_list,
                delay_seconds=delay_seconds,
                client=discord_client,
            )
            mark_posted_to_discord(db_path=db_path, job_ids=posted_ids)
            if on_db_saved is not None:
                res = on_db_saved()
                if inspect.isawaitable(res):
                    await res

        await send_discord_text(
            bot_token=bot_token,
            channel_id=src_env["DISCORD_ALERTS_CHANNEL_ID"],
            content=format_alerts_telemetry(telemetry),
            client=discord_client,
        )

    return telemetry
