from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from services.job_agent.filters.rules import (
    TargetingConfig,
    _clean_text,
    apply_rules,
    compile_specific_target_regex,
    extract_target_role_terms,
    is_local_location,
    is_off_target_role_title,
    user_targets_clinical_profession,
)
from services.job_agent.schemas import FitExtraction
from services.private_llm.client import PrivateLLMClient, extra_body_for

logger = logging.getLogger(__name__)

_NON_DS_CLINICAL_JD_RE = re.compile(
    r"\b(?:medical\s+lab(?:oratory)?\s+scien\w*|med\s+lab\s+scien\w*|"
    r"mlscn|medical\s+laboratory\s+science\s+council|hematology|phlebotomy|"
    r"histopathology|urinalysis|specimen\s+collection|dispensary|ward\s+rounds|"
    r"clinical\s+nursing|patient\s+bedside)\b",
    re.IGNORECASE,
)
_DS_ML_JD_SIGNAL_RE = re.compile(
    r"\b(?:machine\s+learning|data\s+scien\w*|pytorch|scikit-learn|xgboost|lightgbm|"
    r"deep\s+learning|bioinformatics|computational\s+biology|predictive\s+model\w*|"
    r"sql\s+queries|power\s+bi|nlp|llm|rag)\b",
    re.IGNORECASE,
)


def penalize_off_target_role_fit(
    job: dict[str, Any],
    fit: FitExtraction,
    profile: dict[str, Any] | None = None,
) -> FitExtraction:
    """Clamp fit scores for roles outside the candidate's configured target search."""
    title = str(job.get("title") or "")
    desc = _clean_text(str(job.get("description") or ""))
    target_terms = extract_target_role_terms(profile)
    skills = [str(x).strip() for x in ((profile or {}).get("skills") or []) if len(str(x).strip()) >= 2]
    jd_signal_re = (
        compile_specific_target_regex([*target_terms, *skills])
        if profile is not None
        else _DS_ML_JD_SIGNAL_RE
    )
    title_off_target = is_off_target_role_title(title, target_terms)
    body_wetlab_only = (
        not user_targets_clinical_profession(target_terms)
        and bool(_NON_DS_CLINICAL_JD_RE.search(f"{title} {desc}"))
        and not bool(jd_signal_re and jd_signal_re.search(f"{title} {desc}"))
    )
    if not (title_off_target or body_wetlab_only):
        return fit
    if fit.fit_score <= 25 and fit.decision == "skip":
        return fit
    return fit.model_copy(
        update={
            "fit_score": min(fit.fit_score, 25),
            "decision": "skip",
            "rationale": f"{fit.rationale} [Penalty: off-target role outside candidate target search]".strip(),
        }
    )


def enforce_auth_rules(
    job: dict[str, Any],
    fit: FitExtraction,
    profile: dict[str, Any] | None = None,
) -> FitExtraction:
    """Deterministically enforce local_locations preservation and configured work-auth boundaries."""
    cfg = TargetingConfig.from_profile(profile)
    title = str(job.get("title") or "")
    location = str(job.get("location") or "")
    desc = str(job.get("description") or "")
    is_remote = bool(job.get("is_remote", False))
    rr = apply_rules(title, location, desc, is_remote, config=cfg)
    flags = set(rr.rule_flags) | set(job.get("rule_flags") or [])

    if "auth:excluded" in flags:
        resolved = "discard"
    elif is_local_location(location, title, cfg.local_locations):
        resolved = "keep_remote"
    elif rr.auth_tag in ("keep_visa", "keep_remote"):
        resolved = rr.auth_tag
    elif rr.auth_tag == "discard":
        resolved = "keep_visa" if fit.auth_tag == "keep_visa" else "discard"
    else:
        resolved = fit.auth_tag

    return fit.model_copy(update={"auth_tag": resolved}) if resolved != fit.auth_tag else fit


def build_fit_messages(job: dict[str, Any], profile: dict[str, Any]) -> list[dict[str, str]]:
    """Build FitAgent prompt dynamically from profile.json positioning tiers and work authorization."""
    tiers = [
        {"tier": t.get("tier"), "name": t.get("name"), "target_roles": t.get("target_roles", [])}
        for t in profile.get("positioning_tiers", [])
    ]
    auth = profile.get("work_authorization") or {}
    targeting = profile.get("targeting") or {}
    compact_profile = {
        "candidate_summary": profile.get("candidate_summary", ""),
        "work_authorization": auth,
        "targeting": {
            "seniority_level": targeting.get("seniority_level", "junior_associate"),
            "exclude_senior_titles": targeting.get("exclude_senior_titles", True),
            "max_required_years": targeting.get("max_required_years", 4),
        },
        "positioning_tiers": tiers,
        "priority_sectors": profile.get("priority_sectors", []),
        "skills": profile.get("skills", []),
        "education": profile.get("education", []),
        "experience": profile.get("experience", []),
        "projects": profile.get("projects", []),
        "links": profile.get("links", {}),
    }

    local_locs = [str(x) for x in (auth.get("local_locations") or []) if str(x).strip()]
    local_desc = ", ".join(local_locs) if local_locs else "the candidate's local market"
    allowed_modes = [str(x) for x in (auth.get("allowed_modes") or []) if str(x).strip()]
    modes_desc = ", ".join(allowed_modes) if allowed_modes else "remote_worldwide, visa_sponsorship, local"
    seniority = str(targeting.get("seniority_level") or "junior_associate")

    tier_lines = [
        f"Tier {t.get('tier')}: {t.get('name')} ({', '.join(t.get('target_roles', [])[:4])})"
        for t in tiers
    ]
    tier_summary = "; ".join(tier_lines) if tier_lines else "roles aligned with candidate skills"

    desc = str(job.get("description") or "")[:3500]
    user_content = (
        f"Candidate profile:\n{json.dumps(compact_profile, ensure_ascii=False)}\n\n"
        f"Job:\nCompany: {job.get('company', '')}\n"
        f"Title: {job.get('title', '')}\n"
        f"Location: {job.get('location', '')} | is_remote={bool(job.get('is_remote', False))}\n"
        f"Raw salary field: {job.get('raw_salary_text')}\n"
        f"Description:\n{desc}"
    )
    system = (
        "Score candidate-role fit, work authorization, disclosed JD compensation, and Path B upside signals. "
        "Return valid JSON matching the schema.\n"
        f"- Candidate positioning tiers: {tier_summary}.\n"
        "- Strict role-alignment rule: Score strictly against the candidate's target_roles in positioning_tiers — "
        "never award high fit scores to a different profession just because of degree, company sector, or keyword overlap "
        "(e.g., if targeting Data Science/ML, score wet-lab MLS/nursing/pharmacy roles low; if targeting Clinical/Medical Laboratory Science, "
        "score matching clinical/MLS roles normally).\n"
        "- Score 80-100 when closely aligned with top priority tiers and priority_sectors; "
        "70-85 for strong core target matches, internships, or research fellowships; "
        "45-69 for stretch roles; 0-40 for off-target roles.\n"
        f"- Respect candidate seniority ({seniority}): if exclude_senior_titles is true, senior/lead/staff/director "
        "roles exceeding max_required_years should NOT receive apply_path_a (mark them stretch or skip). "
        "Do NOT zero out fit_score due to geography; reflect geography in auth_tag.\n"
        f"- auth_tag: keep_remote (remote matching allowed_modes [{modes_desc}], OR onsite/hybrid in local_locations [{local_desc}]), "
        "keep_visa (visa sponsorship or relocation support explicitly offered), "
        f"discard (region-locked outside [{local_desc}] and [{modes_desc}] without sponsorship, or clearance/citizenship mismatch), "
        "review_unclear (otherwise).\n"
        "- path_b_signals: extract credible upside signals from the JD such as mentorship, full-time conversion/retention, "
        "graduate/internship/fellowship/apprenticeship track, or visa sponsorship.\n"
        "- is_junior_or_intern: true for intern, graduate, trainee, apprentice, fellowship, or entry-level junior roles.\n"
        "- missing_skills: up to 5 short canonical skill tags (1-4 words each, e.g. 'JAX', 'PySpark', 'RAG', 'Kubernetes') "
        "missing from the candidate profile; never full sentences.\n"
        "- disclosed_salary_min / disclosed_salary_max / disclosed_salary_currency (USD|EUR|GBP|CAD|NGN|AUD|INR|CHF) / "
        "disclosed_salary_period (annual|monthly|hourly): extract ONLY if explicitly stated in the JD; otherwise null."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user_content}]


async def _score_one_fit(
    job: dict[str, Any],
    profile: dict[str, Any],
    client: PrivateLLMClient,
    model: str,
    extra_body: dict[str, Any] | None,
) -> FitExtraction | None:
    try:
        raw = await client.complete_json(
            model=model,
            messages=build_fit_messages(job, profile),
            schema=FitExtraction,
            temperature=0.0,
            max_tokens=768,
            extra_body=extra_body,
        )
        fit = penalize_off_target_role_fit(
            job, FitExtraction.model_validate_json(raw), profile=profile
        )
        return enforce_auth_rules(job, fit, profile=profile)
    except Exception as exc:
        logger.warning("FitAgent failed for job %s (%s): %s", job.get("id"), job.get("title"), exc)
        return None


async def score_fit_batch(
    jobs: list[dict[str, Any]],
    profile: dict[str, Any],
    client: PrivateLLMClient,
    model: str,
) -> list[FitExtraction | None]:
    """Score role fit concurrently for trust-passing jobs via PrivateLLMClient's semaphore."""
    if not jobs:
        return []
    extra_body = extra_body_for(model)
    return list(
        await asyncio.gather(
            *(_score_one_fit(job, profile, client, model, extra_body) for job in jobs)
        )
    )
