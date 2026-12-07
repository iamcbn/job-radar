from __future__ import annotations

import asyncio
import logging
from typing import Any

from services.job_agent.schemas import TrustAssessment
from services.private_llm.client import PrivateLLMClient

logger = logging.getLogger(__name__)


def _extra_body_for(model: str) -> dict[str, Any] | None:
    return {"chat_template_kwargs": {"enable_thinking": False}} if "qwen3" in model.lower() else None


def build_trust_messages(job: dict[str, Any]) -> list[dict[str, str]]:
    """Build TrustAgent prompt with Stage 2 rule_flags and Stage 1 longitudinal history."""
    desc = str(job.get("description") or "")[:3500]
    rule_flags = job.get("rule_flags") or []
    user_content = (
        f"Company: {job.get('company', '')}\n"
        f"Title: {job.get('title', '')}\n"
        f"Location: {job.get('location', '')} | is_remote={bool(job.get('is_remote', False))}\n"
        f"Salary text: {job.get('raw_salary_text')}\n"
        f"Stage 2 rule_flags: {rule_flags}\n"
        f"Repost count: {job.get('repost_count', 0)} | Days open: {job.get('days_open', 0)}\n\n"
        f"Description:\n{desc}"
    )
    system = (
        "Classify job postings into scam, ghost, or legit. Return valid JSON matching the schema.\n"
        "- scam (trust_score 0-35): upfront/equipment/training fees or deposits, cashier's check, crypto deposit, "
        "wire funds, interviews exclusively via WhatsApp/Telegram, free webmail contacts (@gmail/@yahoo/@outlook/@protonmail), "
        "instant offer without technical interview, unrealistic pay with zero experience, or requesting passport/bank routing before hiring.\n"
        "- Anti-false-positive rule: Do NOT mark a real company listing as scam just because its legal footer warns applicants "
        "about scams (e.g. 'we never charge fees or interview on Telegram').\n"
        "- ghost (trust_score 40-55): evergreen talent pools/pipelines with no active headcount, continuous recruitment, "
        "or stale postings (repost_count >= 3, days_open > 365, or days_open > 75 with evergreen copy).\n"
        "- legit (trust_score 65-100): normal specific role at an identifiable company without scam or ghost signals."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user_content}]


async def _score_one_trust(
    job: dict[str, Any],
    client: PrivateLLMClient,
    model: str,
    extra_body: dict[str, Any] | None,
) -> TrustAssessment | None:
    try:
        raw = await client.complete_json(
            model=model,
            messages=build_trust_messages(job),
            schema=TrustAssessment,
            temperature=0.0,
            max_tokens=512,
            extra_body=extra_body,
        )
        return TrustAssessment.model_validate_json(raw)
    except Exception as exc:
        logger.warning("TrustAgent failed for job %s (%s): %s", job.get("id"), job.get("title"), exc)
        return None


async def score_trust_batch(
    jobs: list[dict[str, Any]],
    client: PrivateLLMClient,
    model: str,
) -> list[TrustAssessment | None]:
    """Score trust concurrently for all shortlisted jobs via PrivateLLMClient's semaphore."""
    if not jobs:
        return []
    extra_body = _extra_body_for(model)
    return list(
        await asyncio.gather(
            *(_score_one_trust(job, client, model, extra_body) for job in jobs)
        )
    )
