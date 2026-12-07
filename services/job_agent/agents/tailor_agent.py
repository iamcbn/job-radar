from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from services.job_agent.grounding import (
    check_outreach_grounding,
    extract_profile_claims,
    filter_grounded_bullets,
)
from services.job_agent.schemas import (
    FitExtraction,
    GroundedBullet,
    TailoredApplication,
)
from services.private_llm.client import PrivateLLMClient

logger = logging.getLogger(__name__)


@dataclass
class TailorResult:
    bullets: list[GroundedBullet]
    outreach_message: str
    linkedin_search_query: str
    grounding_retries: int = 0
    dropped_bullets: int = 0
    grounding_failed: bool = False


def _extra_body_for(model: str) -> dict[str, Any] | None:
    return {"chat_template_kwargs": {"enable_thinking": False}} if "qwen3" in model.lower() else None


_CLAIM_LEAK_RE = re.compile(
    r"(?:,?\s*as\s+(?:seen|noted|detailed)\s+in\s+)?\bclaim_id\b\s*[:=]?\s*['\"`]?[A-Za-z0-9_:-]+['\"`]?"
    r"|\[(?:claim[_ ]?id\s*[:=]?\s*)?[a-z]+_[a-z0-9_]+\]",
    re.IGNORECASE,
)


def _clean_claim_id_leaks(text: str) -> str:
    """Strip accidentally leaked claim_id tokens from human-facing prose."""
    cleaned = _CLAIM_LEAK_RE.sub("", text or "")
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([,.;:!?])", r"\1", cleaned)
    cleaned = re.sub(r",\s*,", ",", cleaned)
    return cleaned.strip()


def _default_linkedin_query(company: str) -> str:
    clean_company = company.strip() or "Company"
    return f'"Engineering Manager" OR "Head of Data" "{clean_company}"'


def fallback_grounded_bullets(
    job: dict[str, Any],
    profile: dict[str, Any],
    limit: int = 4,
) -> list[GroundedBullet]:
    """Select top profile claims by JD keyword overlap as 100%-grounded fallback bullets."""
    claims = extract_profile_claims(profile)
    if not claims:
        return []
    job_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9+#.-]+", f"{job.get('title', '')} {job.get('description', '')}".lower())
        if len(tok) >= 3
    }
    scored: list[tuple[int, int, str, str]] = []
    for idx, (cid, text) in enumerate(claims.items()):
        claim_tokens = set(re.findall(r"[a-z0-9+#.-]+", text.lower()))
        overlap = len(job_tokens & claim_tokens)
        scored.append((-overlap, idx, cid, _clean_claim_id_leaks(text)))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [
        GroundedBullet(text=text, source_claim_ids=[cid])
        for _, _, cid, text in scored[:limit]
        if text
    ]


def fallback_outreach_message(
    job: dict[str, Any],
    profile: dict[str, Any],
    bullets: list[GroundedBullet] | list[dict[str, Any]] | None = None,
) -> str:
    """Build a concise 3-sentence grounded outreach note with zero invented numbers."""
    company = str(job.get("company") or "your team").strip()
    title = str(job.get("title") or "this role").strip()

    highlight = ""
    if bullets:
        first = bullets[0]
        highlight = first.text if isinstance(first, GroundedBullet) else str(first.get("text") or "")
    if not highlight:
        claims = list(extract_profile_claims(profile).values())
        highlight = claims[0] if claims else str(profile.get("candidate_summary") or "")
    highlight = _clean_claim_id_leaks(highlight).rstrip(".")

    msg = (
        f"Hi {company} team, I applied for the {title} role because my background aligns closely with what you are building. "
        + (f"Most relevantly: {highlight}. " if highlight else "")
        + "Would appreciate a brief chat if my experience looks like a match."
    )
    return _clean_claim_id_leaks(msg)


def build_tailor_messages(
    job: dict[str, Any],
    profile: dict[str, Any],
    fit: FitExtraction | None = None,
    retry_feedback: str | None = None,
) -> list[dict[str, str]]:
    """Build TailorAgent prompt requiring claim-grounded bullets, 3-sentence outreach, and LinkedIn query."""
    claims = [{"id": cid, "text": text} for cid, text in extract_profile_claims(profile).items()]
    desc = str(job.get("description") or "")[:3000]
    missing = fit.missing_skills if fit else []

    user_parts = [
        f"Company: {job.get('company', '')}",
        f"Target role: {job.get('title', '')}",
        f"Missing skills to avoid claiming: {', '.join(missing) or 'none'}",
        f"Description:\n{desc}",
        f"Verified candidate claims (ONLY source of metrics/facts):\n{json.dumps(claims, ensure_ascii=False)}",
    ]
    if retry_feedback:
        user_parts.append(
            "PREVIOUS DRAFT FAILED GROUNDING CHECK. Fix these exact violations and keep every "
            f"number/percentage strictly verbatim from cited claims:\n{retry_feedback}"
        )

    system = (
        "Generate a grounded application pack in JSON matching the schema.\n"
        "1. bullets: 3-5 tailored CV bullets grounded strictly in Verified candidate claims.\n"
        "   - Every source_claim_ids entry MUST be an exact id from the verified claims list.\n"
        "   - Zero-fabrication number rule: NEVER write any digit, number, or percentage (0-9, %) "
        "in a bullet unless that exact token appears verbatim in its cited source_claim_ids.\n"
        "2. outreach_message: concise 3-sentence hiring-manager outreach draft: "
        "(a) specific hook on the company/role, (b) 1 verified project or metric from claims, "
        "(c) low-friction ask. Cite used claim ID(s) in outreach_claim_ids and follow the exact same "
        "zero-fabrication number rule.\n"
        "   - NEVER mention claim IDs or the phrase 'claim_id' inside bullet text or outreach_message — "
        "put claim IDs ONLY in source_claim_ids / outreach_claim_ids.\n"
        "   - Avoid casual digits not verbatim in cited claims (write 'two-stage' or 'brief chat', "
        "not '2-stage' or '3-line').\n"
        "3. linkedin_search_query: manual LinkedIn boolean query targeting the hiring manager at the company, "
        'e.g. "Engineering Manager" OR "Head of Data" "<Company>".'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(user_parts)}]


def validate_tailor_output(
    app_draft: TailoredApplication,
    profile: dict[str, Any],
    job: dict[str, Any],
) -> tuple[list[GroundedBullet], str, list[dict[str, Any]], list[dict[str, Any]]]:
    cleaned_bullets = [
        GroundedBullet(text=_clean_claim_id_leaks(b.text) or b.text, source_claim_ids=b.source_claim_ids)
        for b in app_draft.bullets
    ]
    cleaned_outreach = _clean_claim_id_leaks(app_draft.outreach_message)
    valid_bullets, bullet_violations = filter_grounded_bullets(cleaned_bullets, profile)
    allowed_ctx = f"{job.get('company', '')} {job.get('title', '')}"
    outreach_violations = check_outreach_grounding(
        cleaned_outreach,
        app_draft.outreach_claim_ids,
        profile,
        allowed_context_text=allowed_ctx,
    )
    return valid_bullets, cleaned_outreach, bullet_violations, outreach_violations


async def tailor_job_with_grounding(
    job: dict[str, Any],
    profile: dict[str, Any],
    fit: FitExtraction | None,
    client: PrivateLLMClient,
    model: str,
) -> TailorResult:
    """Draft bullets + outreach + LinkedIn query with 1 grounding retry and unverified-bullet drop."""
    extra_body = _extra_body_for(model)
    company = str(job.get("company") or "")
    fallback_query = _default_linkedin_query(company)

    retry_feedback: str | None = None
    retries = 0
    last_valid_bullets: list[GroundedBullet] = []
    last_total_bullets = 0
    last_outreach = ""
    last_query = fallback_query
    had_violation = False

    for attempt in range(2):
        try:
            raw = await client.complete_json(
                model=model,
                messages=build_tailor_messages(job, profile, fit, retry_feedback=retry_feedback),
                schema=TailoredApplication,
                temperature=0.0,
                max_tokens=1200,
                extra_body=extra_body,
            )
            parsed = TailoredApplication.model_validate_json(raw)
        except (ValidationError, ValueError, Exception) as exc:
            had_violation = True
            logger.warning(
                "TailorAgent attempt %d failed for job %s: %s", attempt + 1, job.get("id"), exc
            )
            if attempt == 0:
                retries = 1
                retry_feedback = f"Previous response was invalid ({type(exc).__name__}). Return strict valid JSON."
                continue
            break

        valid_bullets, outreach_msg, bullet_v, outreach_v = validate_tailor_output(parsed, profile, job)
        all_v = bullet_v + outreach_v
        last_valid_bullets = valid_bullets
        last_total_bullets = len(parsed.bullets)
        last_query = parsed.linkedin_search_query.strip() or fallback_query
        last_outreach = "" if outreach_v else outreach_msg

        if not all_v:
            return TailorResult(
                bullets=valid_bullets,
                outreach_message=outreach_msg,
                linkedin_search_query=last_query,
                grounding_retries=retries,
                dropped_bullets=0,
                grounding_failed=False,
            )

        had_violation = True
        if attempt == 0:
            retries = 1
            retry_feedback = "; ".join(v["detail"] for v in all_v[:6])
            continue

    dropped = max(0, last_total_bullets - len(last_valid_bullets))
    if not last_valid_bullets:
        last_valid_bullets = fallback_grounded_bullets(job, profile, limit=4)
    if not last_outreach:
        last_outreach = fallback_outreach_message(job, profile, last_valid_bullets)
    return TailorResult(
        bullets=last_valid_bullets,
        outreach_message=last_outreach,
        linkedin_search_query=last_query,
        grounding_retries=retries,
        dropped_bullets=dropped,
        grounding_failed=had_violation,
    )


async def tailor_winners_batch(
    items: list[tuple[dict[str, Any], FitExtraction | None]],
    profile: dict[str, Any],
    client: PrivateLLMClient,
    model: str,
) -> list[TailorResult]:
    """Run TailorAgent + Hard Grounding Gate concurrently on top daily winners."""
    if not items:
        return []
    return list(
        await asyncio.gather(
            *(tailor_job_with_grounding(job, profile, fit, client, model) for job, fit in items)
        )
    )
