from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any, Mapping

from pydantic import ValidationError

from services.job_agent.filters.rules import _clean_text
from services.job_agent.grounding import (
    check_outreach_grounding,
    extract_profile_claims,
    filter_grounded_bullets,
)
from services.job_agent.schemas import (
    CoverLetterDraft,
    FitExtraction,
    GroundedBullet,
    TailoredApplication,
    TailoredSummaryDraft,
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
    tailored_summary: str = ""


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


_BIO_JD_RE = re.compile(
    r"\b(?:bio(?:chem(?:istry|ist)?|log(?:y|ical)|tech(?:nology)?|informatics|medical|science|sciences)?|"
    r"clinical|health\s*care|healthcare|medical|pharma(?:ceutical)?|genomics?|proteomics?|protein|"
    r"wet\s*lab|life\s+sciences?|drug\s+discovery|diagnostics?|patient|hospital|neuroscience|sleep\s+disorder)\b",
    re.IGNORECASE,
)
_OFF_DOMAIN_BIO_RE = re.compile(
    r"\b(?:biochem(?:istry|ist)?|wet\s*lab|molecular\s+biology)\b",
    re.IGNORECASE,
)
_NON_ENGLISH_WORDS_RE = re.compile(
    r"\b(?:ich|und|für|meine[rnms]?|sehr|freue|mich|ihre[rnm]?|bewerbung|zusammenzuarbeiten|"
    r"dass|sowie|durch|bei|nicht|sondern|auch|diese[rsmn]?|haben|habe|werden|wurde|vielen|"
    r"gelegenheit|erfahrungen?|entwicklung|kenntnisse|nous|vous|avec|pour|dans|cette|sont|"
    r"très|candidature|poste|entreprise|para|como|esta|este|muy|puesto|empresa|solicitud|gracias)\b",
    re.IGNORECASE,
)


def _candidate_language(profile: Mapping[str, Any]) -> str:
    return str(profile.get("language") or profile.get("preferred_language") or "English").strip() or "English"


def _check_language_violations(
    text: str,
    profile: Mapping[str, Any],
) -> list[dict[str, Any]]:
    lang = _candidate_language(profile)
    if lang.lower().startswith("en") and len(_NON_ENGLISH_WORDS_RE.findall(text or "")) >= 3:
        return [
            {
                "type": "wrong_language",
                "detail": f"Output is not in {lang}. Write the entire response strictly in {lang}, even when the JD is in another language.",
            }
        ]
    return []


def _is_bio_jd(job: Mapping[str, Any]) -> bool:
    blob = f"{job.get('title', '')} {_clean_text(str(job.get('description') or ''))}"
    return bool(_BIO_JD_RE.search(blob))


def _check_off_domain_violations(
    text: str,
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not text or _is_bio_jd(job) or not _OFF_DOMAIN_BIO_RE.search(text):
        return []
    non_bio_degrees = [
        str(ed.get("degree") or "").strip()
        for ed in (profile.get("education") or [])
        if isinstance(ed, Mapping)
        and str(ed.get("degree") or "").strip()
        and not _OFF_DOMAIN_BIO_RE.search(json.dumps(ed, ensure_ascii=False))
    ]
    preferred = non_bio_degrees[0] if non_bio_degrees else "the candidate's AI/technical background"
    return [
        {
            "type": "off_domain_background",
            "detail": (
                f"Target JD does not ask for biochemistry or biology; omit biochemistry and highlight {preferred} instead."
            ),
        }
    ]


def _filter_profile_for_jd(
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Filter off-domain bio context on non-bio JDs and rank skills/projects by JD relevance."""
    from services.job_agent.cv_pdf import rank_projects_for_job, rank_skills_for_job

    is_bio = _is_bio_jd(job)
    job_text = f"{job.get('title', '')}\n{job.get('company', '')}\n{_clean_text(str(job.get('description') or ''))}"

    raw_skills = [str(s).strip() for s in (profile.get("skills") or []) if str(s).strip()]
    if not is_bio:
        non_bio_skills = [s for s in raw_skills if not _OFF_DOMAIN_BIO_RE.search(s)]
        raw_skills = non_bio_skills or raw_skills
    ranked_skills = rank_skills_for_job(raw_skills, job_text)

    raw_projects = [dict(p) for p in (profile.get("projects") or []) if isinstance(p, Mapping)]
    ranked_projects = rank_projects_for_job(raw_projects, job_text, profile_skills=ranked_skills)

    raw_edu = [dict(ed) for ed in (profile.get("education") or []) if isinstance(ed, Mapping)]
    if not is_bio and raw_edu:
        non_bio_edu = [ed for ed in raw_edu if not _OFF_DOMAIN_BIO_RE.search(json.dumps(ed, ensure_ascii=False))]
        filtered_edu = non_bio_edu or raw_edu
    else:
        filtered_edu = raw_edu

    raw_summary = _clean_claim_id_leaks(str(profile.get("candidate_summary") or ""))
    include_summary = bool(raw_summary) and (is_bio or not _OFF_DOMAIN_BIO_RE.search(raw_summary))

    profile_ctx: dict[str, Any] = {}
    display_loc = str(profile.get("display_location") or profile.get("location") or "").strip()
    if display_loc:
        profile_ctx["display_location"] = display_loc
    if include_summary:
        profile_ctx["candidate_summary"] = raw_summary
    profile_ctx["education"] = filtered_edu[:3]
    profile_ctx["skills"] = ranked_skills[:25]
    profile_ctx["experience"] = list(profile.get("experience") or [])[:4]
    profile_ctx["projects"] = ranked_projects[:4]

    claims_list = [{"id": cid, "text": text} for cid, text in extract_profile_claims(dict(profile)).items()]
    if not is_bio and claims_list:
        non_bio_claims = [c for c in claims_list if not _OFF_DOMAIN_BIO_RE.search(c["text"])]
        claims_list = non_bio_claims or claims_list

    return profile_ctx, claims_list


def build_tailor_messages(
    job: dict[str, Any],
    profile: dict[str, Any],
    fit: FitExtraction | None = None,
    retry_feedback: str | None = None,
) -> list[dict[str, str]]:
    """Build TailorAgent prompt requiring claim-grounded bullets, 3-sentence outreach, and LinkedIn query."""
    profile_ctx, claims = _filter_profile_for_jd(job, profile)
    desc = str(job.get("description") or "")[:3000]
    missing = fit.missing_skills if fit else []

    user_parts = [
        f"Company: {job.get('company', '')}",
        f"Target role: {job.get('title', '')}",
        f"Missing skills to avoid claiming: {', '.join(missing) or 'none'}",
        f"Description:\n{desc}",
        f"Candidate education & top projects:\n{json.dumps({'education': profile_ctx['education'], 'projects': profile_ctx['projects']}, ensure_ascii=False)}",
        f"Verified candidate claims (ONLY source of metrics/facts):\n{json.dumps(claims, ensure_ascii=False)}",
    ]
    if retry_feedback:
        user_parts.append(
            "PREVIOUS DRAFT FAILED GROUNDING CHECK. Fix these exact violations and keep every "
            f"number/percentage strictly verbatim from cited claims:\n{retry_feedback}"
        )

    lang = _candidate_language(profile)
    system = (
        "Generate a grounded application pack in JSON matching the schema.\n"
        f"- LANGUAGE RULE: Write ALL output text strictly in {lang}, even if the job description is in another language.\n"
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
        'e.g. "Engineering Manager" OR "Head of Data" "<Company>".\n'
        "4. tailored_summary: concise 2-3 sentence CV Professional Summary tailored to this JD, "
        "grounded strictly in Verified candidate claims (same zero-fabrication number rule; never include claim IDs). "
        "RELEVANCE FILTER: highlight only skills, experience, projects, degrees, and domains that directly reinforce "
        "the target JD — omit unrelated academic majors/degrees or prior domains/industries."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n\n".join(user_parts)}]


def validate_tailor_output(
    app_draft: TailoredApplication,
    profile: dict[str, Any],
    job: dict[str, Any],
) -> tuple[list[GroundedBullet], str, str, list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    cleaned_bullets = [
        GroundedBullet(text=_clean_claim_id_leaks(b.text) or b.text, source_claim_ids=b.source_claim_ids)
        for b in app_draft.bullets
    ]
    cleaned_outreach = _clean_claim_id_leaks(app_draft.outreach_message)
    cleaned_summary = _clean_claim_id_leaks(app_draft.tailored_summary)
    valid_bullets, bullet_violations = filter_grounded_bullets(cleaned_bullets, profile)
    lang_valid_bullets: list[GroundedBullet] = []
    for idx, b in enumerate(valid_bullets):
        lv = _check_language_violations(b.text, profile)
        if lv:
            bullet_violations.extend({**v, "bullet_index": idx} for v in lv)
        else:
            lang_valid_bullets.append(b)
    valid_bullets = lang_valid_bullets
    allowed_ctx = f"{job.get('company', '')} {job.get('title', '')}"
    outreach_violations = check_outreach_grounding(
        cleaned_outreach,
        app_draft.outreach_claim_ids,
        profile,
        allowed_context_text=allowed_ctx,
    )
    outreach_violations.extend(_check_language_violations(cleaned_outreach, profile))
    summary_ctx = f"{allowed_ctx} {_clean_text(str(job.get('description') or ''))[:1000]}"
    summary_violations = (
        check_outreach_grounding(cleaned_summary, [], profile, allowed_context_text=summary_ctx)
        if cleaned_summary
        else []
    )
    if cleaned_summary:
        summary_violations.extend(_check_off_domain_violations(cleaned_summary, job, profile))
        summary_violations.extend(_check_language_violations(cleaned_summary, profile))
    return valid_bullets, cleaned_outreach, cleaned_summary, bullet_violations, outreach_violations, summary_violations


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
    last_summary = ""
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

        valid_bullets, outreach_msg, summary_text, bullet_v, outreach_v, summary_v = validate_tailor_output(
            parsed, profile, job
        )
        all_v = bullet_v + outreach_v + summary_v
        last_valid_bullets = valid_bullets
        last_total_bullets = len(parsed.bullets)
        last_query = parsed.linkedin_search_query.strip() or fallback_query
        last_outreach = "" if outreach_v else outreach_msg
        last_summary = "" if summary_v else summary_text

        if not all_v:
            return TailorResult(
                bullets=valid_bullets,
                outreach_message=outreach_msg,
                linkedin_search_query=last_query,
                grounding_retries=retries,
                dropped_bullets=0,
                grounding_failed=False,
                tailored_summary=last_summary,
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
    if not last_summary:
        last_summary = fallback_tailored_summary(job, profile)
    return TailorResult(
        bullets=last_valid_bullets,
        outreach_message=last_outreach,
        linkedin_search_query=last_query,
        grounding_retries=retries,
        dropped_bullets=dropped,
        grounding_failed=had_violation,
        tailored_summary=last_summary,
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


def _select_matching_skills(skills: list[str], job_text: str, limit: int = 6) -> list[str]:
    haystack = (job_text or "").lower()
    tokens = set(re.findall(r"[a-z0-9+#.-]+", haystack))
    matched: list[str] = []
    other: list[str] = []
    for raw in skills:
        skill = str(raw).strip()
        if not skill:
            continue
        parts = [p.strip().lower() for p in re.split(r"[/,()]+", skill) if p.strip()]
        is_hit = any((part in haystack if len(part) >= 3 else part in tokens) for part in parts)
        (matched if is_hit else other).append(skill)
    return (matched + other)[:limit]


def fallback_cover_letter(
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a 100%-grounded 3-paragraph cover letter from profile experience, projects, and JD."""
    title = str(job.get("title") or "this role").strip()
    company = str(job.get("company") or "your team").strip()
    desc = _clean_text(str(job.get("description") or ""))
    job_text = f"{title}\n{company}\n{desc}"
    job_tokens = {t for t in re.findall(r"[a-z0-9+#.-]+", job_text.lower()) if len(t) >= 3}

    matched_skills = _select_matching_skills([str(s) for s in (profile.get("skills") or [])], job_text, limit=6)
    skills_phrase = ", ".join(matched_skills)

    bullets = fallback_grounded_bullets(dict(job), dict(profile), limit=3)
    cited_ids = list(dict.fromkeys(cid for b in bullets for cid in b.source_claim_ids))

    experience = list(profile.get("experience") or [])
    exp_line = ""
    if experience:
        def _exp_score(exp: Mapping[str, Any]) -> int:
            blob = f"{exp.get('role', '')} {exp.get('company', '')} {' '.join(exp.get('highlights') or [])}".lower()
            return len(job_tokens & set(re.findall(r"[a-z0-9+#.-]+", blob)))

        best_exp = max(experience, key=_exp_score)
        exp_role = str(best_exp.get("role") or "").strip()
        exp_co = str(best_exp.get("company") or "").strip()
        exp_highlights = [str(h).strip() for h in (best_exp.get("highlights") or []) if str(h).strip()]
        top_h = ""
        if exp_highlights:
            top_h = max(
                exp_highlights,
                key=lambda h: len(job_tokens & set(re.findall(r"[a-z0-9+#.-]+", h.lower()))),
            )
        role_ctx = " at ".join(p for p in (exp_role, exp_co) if p)
        if role_ctx and top_h:
            exp_line = f"In my work as {role_ctx}, I {top_h[0].lower() + top_h[1:]}" if len(top_h) > 1 else top_h
        elif top_h:
            exp_line = top_h
    if not exp_line and bullets:
        exp_line = bullets[0].text

    projects = list(profile.get("projects") or [])
    proj_line = ""
    if projects:
        def _proj_score(proj: Mapping[str, Any]) -> int:
            blob = (
                f"{proj.get('name', '')} {proj.get('stack', '')} "
                f"{proj.get('summary', '')} {' '.join(proj.get('highlights') or [])}"
            ).lower()
            return len(job_tokens & set(re.findall(r"[a-z0-9+#.-]+", blob)))

        best_proj = max(projects, key=_proj_score)
        p_name = str(best_proj.get("name") or "").strip()
        p_highlights = [str(h).strip() for h in (best_proj.get("highlights") or []) if str(h).strip()]
        p_detail = p_highlights[0] if p_highlights else str(best_proj.get("summary") or "").strip()
        if p_name and p_detail:
            proj_line = f"Additionally, on {p_name}, I {p_detail[0].lower() + p_detail[1:]}" if len(p_detail) > 1 else f"Additionally, on {p_name}: {p_detail}"
        elif p_detail:
            proj_line = p_detail
    if not proj_line and len(bullets) > 1:
        proj_line = bullets[1].text

    display_loc = str(profile.get("display_location") or profile.get("location") or "").strip()
    p1 = (
        f"I am writing to express my interest in the {title} position at {company}. "
        + (
            f"With hands-on experience across {skills_phrase}, my background aligns closely with the technical requirements of this role."
            if skills_phrase
            else "My background in applied data science and machine learning systems aligns closely with the requirements of this role."
        )
    )
    p2_parts = [_clean_claim_id_leaks(x).rstrip(".") + "." for x in (exp_line, proj_line) if x and x.strip()]
    p2 = " ".join(p2_parts) if p2_parts else _clean_claim_id_leaks(
        str(profile.get("candidate_summary") or "I bring hands-on experience delivering production data and ML workflows.")
    )
    loc_intro = f"Based in {display_loc}, I " if display_loc else "I "
    p3 = (
        f"{loc_intro}would welcome the opportunity to contribute to {company} "
        f"in the {title} role and discuss how my experience can support your goals."
    )

    return {
        "greeting": f"Dear {company} Hiring Team," if company else "Dear Hiring Team,",
        "paragraphs": [_clean_claim_id_leaks(p) for p in (p1, p2, p3) if _clean_claim_id_leaks(p)],
        "closing": "Sincerely,",
        "source_claim_ids": cited_ids,
        "grounding_failed": False,
    }


async def generate_cover_letter_with_grounding(
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    llm_client: PrivateLLMClient | None = None,
    model: str | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Generate a tailored, claim-grounded cover letter from CV/profile and JD with deterministic fallback."""
    src_env = env if env is not None else os.environ
    llm_url = (src_env.get("PRIVATE_LLM_URL") or src_env.get("OPENAI_BASE_URL") or "").strip()
    llm_key = (src_env.get("PRIVATE_LLM_API_KEY") or src_env.get("OPENAI_API_KEY") or "").strip()
    claims_map = extract_profile_claims(dict(profile))
    if not claims_map or (llm_client is None and (not llm_url or not llm_key)):
        return fallback_cover_letter(job, profile)

    resolved_model = (
        model or src_env.get("PRIVATE_LLM_MODEL") or src_env.get("OPENAI_MODEL") or "Qwen/Qwen2.5-14B-Instruct-AWQ"
    ).strip()
    company = str(job.get("company") or "").strip()
    title = str(job.get("title") or "").strip()
    location = str(job.get("location") or "").strip()
    display_loc = str(profile.get("display_location") or profile.get("location") or "").strip()
    clean_desc = _clean_text(str(job.get("description") or ""))[:3500]
    profile_ctx, claims_list = _filter_profile_for_jd(job, profile)
    allowed_ctx = f"{company} {title} {display_loc} {clean_desc[:1000]}"

    lang = _candidate_language(profile)
    system = (
        "Write a tailored, professional cover letter in strict JSON matching CoverLetterDraft.\n"
        f"- LANGUAGE RULE: Write ALL output text (greeting, paragraphs, closing) strictly in {lang}, even if the job description is in another language.\n"
        "- Ground the letter strictly in the candidate's CV/profile experience, projects, skills, and the job description.\n"
        "- Write 3 concise, high-signal paragraphs (~220-320 words total):\n"
        "  1. Why this specific role/company and how the candidate's core background (and most relevant degree from education when appropriate) fits the JD.\n"
        "  2. Concrete, relevant experience & project evidence mapped directly to the JD's requirements.\n"
        "  3. Work readiness (referencing display_location if provided) and polite call to action.\n"
        "- STRICT ZERO-FABRICATION NUMBER RULE: NEVER write any digit, number, or percentage (0-9, %) "
        "unless that exact token appears verbatim in Verified candidate claims, display_location, or the job description/title/company.\n"
        "- RELEVANCE FILTER: Mention only skills, experience, projects, degrees, and domain backgrounds that directly reinforce the target JD. Omit unrelated academic majors, degrees, or prior industries/domains that the JD does not ask for.\n"
        "- Cite all claim IDs used in source_claim_ids.\n"
        "- NEVER include claim IDs, the phrase 'claim_id', or phone numbers anywhere in the letter."
    )

    owns_llm = llm_client is None
    client = llm_client or PrivateLLMClient(base_url=llm_url, api_key=llm_key, max_concurrency=2)
    retry_feedback: str | None = None
    try:
        for attempt in range(2):
            user_parts = [
                f"Company: {company}",
                f"Target Role: {title}",
                f"Job Location: {location}",
                f"Job Description:\n{clean_desc}",
                f"Candidate Profile:\n{json.dumps(profile_ctx, ensure_ascii=False)}",
                f"Verified candidate claims (ONLY source of metrics/facts):\n{json.dumps(claims_list, ensure_ascii=False)}",
            ]
            if retry_feedback:
                user_parts.append(
                    "PREVIOUS DRAFT FAILED VALIDATION. Fix these exact issues and keep every number verbatim "
                    f"from verified claims or JD:\n{retry_feedback}"
                )
            try:
                raw = await client.complete_json(
                    model=resolved_model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": "\n\n".join(user_parts)},
                    ],
                    schema=CoverLetterDraft,
                    temperature=0.2,
                    max_tokens=1100,
                    extra_body=_extra_body_for(resolved_model),
                )
                draft = CoverLetterDraft.model_validate_json(raw)
            except (ValidationError, ValueError, Exception) as exc:
                logger.warning("CoverLetter attempt %d failed for %s: %s", attempt + 1, company, exc)
                if attempt == 0:
                    retry_feedback = f"Previous response was invalid ({type(exc).__name__}). Return strict valid JSON."
                    continue
                break

            paragraphs = [_clean_claim_id_leaks(p) for p in draft.paragraphs if _clean_claim_id_leaks(p)]
            joined = "\n\n".join(paragraphs)
            violations = check_outreach_grounding(
                joined,
                draft.source_claim_ids,
                dict(profile),
                allowed_context_text=allowed_ctx,
            )
            violations.extend(_check_off_domain_violations(joined, job, profile))
            violations.extend(_check_language_violations(joined, profile))
            if len(paragraphs) < 2:
                violations.append({"type": "too_short", "detail": "Provide 2-4 non-empty paragraphs."})

            if not violations:
                return {
                    "greeting": _clean_claim_id_leaks(draft.greeting) or "Dear Hiring Team,",
                    "paragraphs": paragraphs,
                    "closing": _clean_claim_id_leaks(draft.closing) or "Sincerely,",
                    "source_claim_ids": list(draft.source_claim_ids),
                    "grounding_failed": False,
                }

            if attempt == 0:
                retry_feedback = "; ".join(v["detail"] for v in violations[:6])
    finally:
        if owns_llm:
            await client.aclose()

    fb = fallback_cover_letter(job, profile)
    fb["grounding_failed"] = True
    return fb


def fallback_tailored_summary(
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> str:
    """Build a deterministic 2-sentence grounded CV Professional Summary filtered to JD relevance."""
    profile_ctx, _ = _filter_profile_for_jd(job, profile)
    title = str(job.get("title") or "Data Scientist & ML Engineer").strip()
    skills = [str(s).strip() for s in (profile_ctx.get("skills") or [])[:4] if str(s).strip()]
    exp_list = [e for e in (profile_ctx.get("experience") or []) if isinstance(e, Mapping)]
    edu_list = [e for e in (profile_ctx.get("education") or []) if isinstance(e, Mapping)]
    proj_list = [p for p in (profile_ctx.get("projects") or []) if isinstance(p, Mapping)]

    parts: list[str] = []
    if exp_list:
        role = str(exp_list[0].get("role") or "").strip()
        co = str(exp_list[0].get("company") or "").strip()
        exp_phrase = f"{role} at {co}".strip() if (role and co) else (role or co)
    else:
        exp_phrase = ""

    lead = f"Applied Data & ML practitioner targeting {title}" if title else "Applied Data & ML practitioner"
    if exp_phrase:
        lead += f" with experience as {exp_phrase}"
    if skills:
        lead += f" across {', '.join(skills)}"
    parts.append(_clean_claim_id_leaks(lead).rstrip(".") + ".")

    second_bits: list[str] = []
    if edu_list:
        deg = str(edu_list[0].get("degree") or "").strip()
        inst = str(edu_list[0].get("institution") or "").strip()
        if deg:
            second_bits.append(f"Pursuing {deg}" + (f" at {inst}" if inst else "") if "master" in deg.lower() else deg)
    if proj_list:
        p_name = str(proj_list[0].get("name") or "").strip()
        if p_name:
            second_bits.append(f"hands-on delivery on {p_name}")
    if second_bits:
        parts.append(_clean_claim_id_leaks(" and ".join(second_bits)).rstrip(".") + ".")
    return " ".join(p for p in parts if p).strip()


async def generate_tailored_summary_with_grounding(
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
    *,
    llm_client: PrivateLLMClient | None = None,
    model: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Generate a tailored, claim-grounded 2-3 sentence CV Professional Summary with deterministic fallback."""
    src_env = env if env is not None else os.environ
    llm_url = (src_env.get("PRIVATE_LLM_URL") or src_env.get("OPENAI_BASE_URL") or "").strip()
    llm_key = (src_env.get("PRIVATE_LLM_API_KEY") or src_env.get("OPENAI_API_KEY") or "").strip()
    profile_ctx, claims_list = _filter_profile_for_jd(job, profile)
    if not claims_list or (llm_client is None and (not llm_url or not llm_key)):
        return fallback_tailored_summary(job, profile)

    resolved_model = (
        model or src_env.get("PRIVATE_LLM_MODEL") or src_env.get("OPENAI_MODEL") or "Qwen/Qwen2.5-14B-Instruct-AWQ"
    ).strip()
    company = str(job.get("company") or "").strip()
    title = str(job.get("title") or "").strip()
    display_loc = str(profile.get("display_location") or profile.get("location") or "").strip()
    clean_desc = _clean_text(str(job.get("description") or ""))[:2500]
    allowed_ctx = f"{company} {title} {display_loc} {clean_desc[:1000]}"

    lang = _candidate_language(profile)
    system = (
        "Write a concise 2-3 sentence CV Professional Summary tailored to this JD in strict JSON matching TailoredSummaryDraft.\n"
        f"- LANGUAGE RULE: Write tailored_summary strictly in {lang}, even if the job description is in another language.\n"
        "- Ground strictly in Candidate Profile and Verified candidate claims.\n"
        "- STRICT ZERO-FABRICATION NUMBER RULE: NEVER write any digit, number, or percentage (0-9, %) "
        "unless that exact token appears verbatim in Verified candidate claims or the job description/title/company.\n"
        "- RELEVANCE FILTER: Highlight only skills, experience, projects, degrees, and domains that directly reinforce the target JD — omit unrelated academic majors/degrees or prior domains.\n"
        "- NEVER include claim IDs, 'claim_id', or phone numbers."
    )

    owns_llm = llm_client is None
    client = llm_client or PrivateLLMClient(base_url=llm_url, api_key=llm_key, max_concurrency=2)
    retry_feedback: str | None = None
    try:
        for attempt in range(2):
            user_parts = [
                f"Company: {company}",
                f"Target Role: {title}",
                f"Job Description:\n{clean_desc}",
                f"Candidate Profile:\n{json.dumps(profile_ctx, ensure_ascii=False)}",
                f"Verified candidate claims (ONLY source of metrics/facts):\n{json.dumps(claims_list, ensure_ascii=False)}",
            ]
            if retry_feedback:
                user_parts.append(
                    "PREVIOUS SUMMARY FAILED VALIDATION. Fix these exact issues:\n" + retry_feedback
                )
            try:
                raw = await client.complete_json(
                    model=resolved_model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": "\n\n".join(user_parts)},
                    ],
                    schema=TailoredSummaryDraft,
                    temperature=0.1,
                    max_tokens=300,
                    extra_body=_extra_body_for(resolved_model),
                )
                draft = TailoredSummaryDraft.model_validate_json(raw)
            except (ValidationError, ValueError, Exception) as exc:
                logger.warning("TailoredSummary attempt %d failed for %s: %s", attempt + 1, company, exc)
                if attempt == 0:
                    retry_feedback = f"Previous response was invalid ({type(exc).__name__}). Return strict valid JSON."
                    continue
                break

            summary_text = _clean_claim_id_leaks(draft.tailored_summary)
            violations = check_outreach_grounding(
                summary_text,
                draft.source_claim_ids,
                dict(profile),
                allowed_context_text=allowed_ctx,
            )
            violations.extend(_check_off_domain_violations(summary_text, job, profile))
            violations.extend(_check_language_violations(summary_text, profile))
            if not violations and summary_text:
                return summary_text
            if attempt == 0:
                retry_feedback = "; ".join(v["detail"] for v in violations[:6])
    finally:
        if owns_llm:
            await client.aclose()

    return fallback_tailored_summary(job, profile)
