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
from services.private_llm.client import PrivateLLMClient, extra_body_for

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


_METRIC_TOKEN_RE = re.compile(r"\b\d+(?:\.\d+)?%|\b\d+x\b|\b\d{2,}\b", re.IGNORECASE)


def _claim_relevance_score(text: str, job_tokens: set[str]) -> tuple[int, int]:
    """Score a claim/highlight by JD token overlap plus quantified-metric boost."""
    claim_tokens = set(re.findall(r"[a-z0-9+#.-]+", (text or "").lower()))
    overlap = len(job_tokens & claim_tokens)
    has_metric = 1 if _METRIC_TOKEN_RE.search(text or "") else 0
    return (overlap * 2 + has_metric, overlap)


def fallback_grounded_bullets(
    job: dict[str, Any],
    profile: dict[str, Any],
    limit: int = 4,
) -> list[GroundedBullet]:
    """Select top JD-filtered profile claims by JD overlap & metrics as 100%-grounded bullets."""
    _, filtered_claims = _filter_profile_for_jd(job, profile)
    claims_items = [(c["id"], c["text"]) for c in filtered_claims] if filtered_claims else list(extract_profile_claims(profile).items())
    if not claims_items:
        return []
    job_tokens = {
        tok
        for tok in re.findall(
            r"[a-z0-9+#.-]+",
            f"{job.get('title', '')} {_clean_text(str(job.get('description') or ''))}".lower(),
        )
        if len(tok) >= 3
    }
    scored: list[tuple[int, int, int, str, str]] = []
    for idx, (cid, text) in enumerate(claims_items):
        score, overlap = _claim_relevance_score(text, job_tokens)
        scored.append((-score, -overlap, idx, cid, _clean_claim_id_leaks(text)))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return [
        GroundedBullet(text=text, source_claim_ids=[cid])
        for _, _, _, cid, text in scored[:limit]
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


_BENEFITS_SECTION_RE = re.compile(
    r"\b(?:benefits\s*(?::|why\s+join)|why\s+join\s+[^.!?\n]{0,40}\?|what\s+we\s+offer|"
    r"perks\s*(?:&|and)\s*benefits|equal[- ]?opportunity\s+employer)\b",
    re.IGNORECASE,
)
_BENEFIT_PHRASE_RE = re.compile(
    r"\b(?:medical|health\s*care|healthcare|dental|vision|hospital|group\s+life|life)\s+"
    r"(?:insurance|coverage|plan|plans|benefits?|stipend|allowance|aid|cover|scheme|leave)\b"
    r"|\b(?:employee\s+wellness|wellness\s+app|sick\s+leave|parental\s+leave|health\s+checkup)\b",
    re.IGNORECASE,
)
_BIO_JD_RE = re.compile(
    r"\b(?:bio(?:chem(?:istry|ist)?|log(?:y|ical)|tech(?:nology)?|informatics|medical|science|sciences)?|"
    r"clinical|health\s*care|healthcare|medical|pharma(?:ceutical)?|genomics?|proteomics?|protein|"
    r"wet\s*lab|life\s+sciences?|drug\s+discovery|diagnostics?|"
    r"patients|patient\s+(?:care|data|outcomes|records|safety|monitoring)|"
    r"hospital|neuroscience|sleep\s+disorder)\b",
    re.IGNORECASE,
)
_OFF_DOMAIN_BIO_RE = re.compile(
    r"\b(?:biochem(?:istry|ist)?|wet\s*lab|molecular\s+biology)\b",
    re.IGNORECASE,
)
_OFF_DOMAIN_SKILL_RE = re.compile(
    r"\b(?:biochem(?:istry|ist)?|biomedical(?:\s+data)?|healthcare\s+analytics|"
    r"clinical(?:\s+nlp)?|wet\s*lab|bioinformatics?|proteomics?|genomics?)\b",
    re.IGNORECASE,
)
_OFF_DOMAIN_PROTEIN_RE = re.compile(
    r"\b(?:protein(?:s|\s+embedding|\s+vector)?|esm-?2|proteomics?|scope\s+dataset|biological\s+accuracy)\b",
    re.IGNORECASE,
)
_OFF_DOMAIN_CLINICAL_RE = re.compile(
    r"\b(?:sleep\s+disorder|sleep\s+apnea|insomnia|clinician\s+portal)\b",
    re.IGNORECASE,
)
_EMBEDDING_JD_RE = re.compile(
    r"\b(?:embeddings?|vector\s+(?:search|retrieval|db|database|index)|faiss|scann|pgvector|pytorch|sentence[- ]transformers|ann\s+recall)\b",
    re.IGNORECASE,
)
_JUNK_PROJECT_RE = re.compile(
    r"(?:\.github\.io\b|\bskills-[a-z0-9-]+|\bmy\s+clone\s+repository\b|\bportfolio\s+website\b|\bpenguin[- ]?clustering\b|\bpenguin\s+species\b)",
    re.IGNORECASE,
)
_LOCAL_TIMEZONE_RE = re.compile(
    r"\b(?:utc\s*[+-]?\s*\d+|gmt\s*[+-]?\s*\d+|time\s*zone|timezone|uk/eu\s+overlap)\b",
    re.IGNORECASE,
)
_NON_ENGLISH_WORDS_RE = re.compile(
    r"\b(?:ich|und|für|meine[rnms]?|sehr|freue|mich|ihre[rnm]?|bewerbung|zusammenzuarbeiten|"
    r"dass|sowie|durch|bei|nicht|sondern|auch|diese[rsmn]?|haben|habe|werden|wurde|vielen|"
    r"gelegenheit|erfahrungen?|entwicklung|kenntnisse|nous|vous|avec|pour|dans|cette|sont|"
    r"très|candidature|poste|entreprise|para|como|esta|este|muy|puesto|empresa|solicitud|gracias)\b",
    re.IGNORECASE,
)


_US_LOCATION_RE = re.compile(
    r"\b(?:united\s+states|usa|u\.s\.a?\.?|america|new\s+york|san\s+francisco|california|texas|"
    r"seattle|austin|boston|chicago|est|edt|cst|cdt|mst|mdt|pst|pdt|utc-[5-8])\b",
    re.IGNORECASE,
)
_UK_COMMONWEALTH_LOCATION_RE = re.compile(
    r"\b(?:uk|u\.k\.|united\s+kingdom|britain|british|england|scotland|wales|london|ireland|dublin|"
    r"nigeria|lagos|abuja|ghana|kenya|south\s+africa|australia|new\s+zealand|india|singapore|"
    r"hong\s+kong|malaysia|europe|eu|uk/eu|germany|france|netherlands|spain|utc\+1|gmt|bst|wat)\b",
    re.IGNORECASE,
)


def _candidate_language(profile: Mapping[str, Any]) -> str:
    raw = str(profile.get("language") or profile.get("preferred_language") or "").strip()
    if raw and raw.lower() != "english":
        return raw
    work_auth = profile.get("work_authorization") or {}
    local_locs = work_auth.get("local_locations") or []
    loc_blob = " ".join(
        str(x)
        for x in (
            profile.get("location"),
            profile.get("local_location"),
            profile.get("display_location"),
            work_auth.get("citizenship"),
            *(local_locs if isinstance(local_locs, list) else []),
        )
        if x
    )
    if _UK_COMMONWEALTH_LOCATION_RE.search(loc_blob) and not _US_LOCATION_RE.search(loc_blob):
        return "British English"
    if _US_LOCATION_RE.search(loc_blob):
        return "American English"
    return "English"


def _check_language_violations(
    text: str,
    profile: Mapping[str, Any],
) -> list[dict[str, Any]]:
    lang = _candidate_language(profile)
    if (lang.lower().startswith("en") or "english" in lang.lower()) and len(_NON_ENGLISH_WORDS_RE.findall(text or "")) >= 3:
        return [
            {
                "type": "wrong_language",
                "detail": f"Output is not in {lang}. Write the entire response strictly in {lang}, even when the JD is in another language.",
            }
        ]
    return []


def is_bio_jd_text(text: str) -> bool:
    """Detect whether a JD is genuinely in healthcare/biotech/life-sciences after stripping benefits boilerplate."""
    cleaned = _clean_text(text or "")
    m = _BENEFITS_SECTION_RE.search(cleaned)
    if m:
        cleaned = cleaned[: m.start()]
    cleaned = _BENEFIT_PHRASE_RE.sub(" ", cleaned)
    return bool(_BIO_JD_RE.search(cleaned))


def _is_bio_jd(job: Mapping[str, Any]) -> bool:
    title = str(job.get("title") or "")
    desc = _clean_text(str(job.get("description") or ""))
    return is_bio_jd_text(f"{title}\n{desc}")


def _is_local_domestic_job(job: Mapping[str, Any], profile: Mapping[str, Any]) -> bool:
    """Return True when the job is in the same country/city as the candidate."""
    job_loc = str(job.get("location") or "").strip().lower()
    if not job_loc:
        return False
    cand_local = str(profile.get("local_location") or "").strip()
    cand_disp = str(profile.get("display_location") or "").strip()
    cand_loc = str(profile.get("location") or "").strip()
    citizenship = str((profile.get("work_authorization") or {}).get("citizenship") or "").strip()

    for src in (cand_local, cand_disp, cand_loc, citizenship):
        for tok in re.findall(r"[a-z]{4,}", src.lower()):
            if tok in {"remote", "overlap", "worldwide", "global", "africa", "emea", "europe", "americas", "apac"}:
                continue
            if re.search(rf"\b{re.escape(tok)}\b", job_loc):
                return True
    for src in (cand_local, citizenship):
        src_low = src.lower()
        if re.search(r"\b(?:united\s+kingdom|uk)\b", src_low) and re.search(r"\b(?:united\s+kingdom|uk)\b", job_loc):
            return True
        if re.search(r"\b(?:united\s+states|usa|u\.s\.)\b", src_low) and re.search(r"\b(?:united\s+states|usa|u\.s\.)\b", job_loc):
            return True
    return False


def _check_local_timezone_violations(
    text: str,
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not text or not _is_local_domestic_job(job, profile):
        return []
    if _LOCAL_TIMEZONE_RE.search(text):
        return [
            {
                "type": "local_timezone_mention",
                "detail": "This is a local/same-country role; do NOT mention UTC/GMT timezone offsets or overlap.",
            }
        ]
    return []


def _check_off_domain_violations(
    text: str,
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not text or _is_bio_jd(job):
        return []
    violations: list[dict[str, Any]] = []
    if _OFF_DOMAIN_BIO_RE.search(text):
        non_bio_degrees = [
            str(ed.get("degree") or "").strip()
            for ed in (profile.get("education") or [])
            if isinstance(ed, Mapping)
            and str(ed.get("degree") or "").strip()
            and not _OFF_DOMAIN_BIO_RE.search(json.dumps(ed, ensure_ascii=False))
        ]
        preferred = non_bio_degrees[0] if non_bio_degrees else "the candidate's AI/technical background"
        violations.append(
            {
                "type": "off_domain_background",
                "detail": (
                    f"Target JD does not ask for biochemistry or biology; omit biochemistry and highlight {preferred} instead."
                ),
            }
        )
    jd_blob = f"{job.get('title', '')} {_clean_text(str(job.get('description') or ''))}"
    if not _EMBEDDING_JD_RE.search(jd_blob) and _OFF_DOMAIN_PROTEIN_RE.search(text):
        violations.append(
            {
                "type": "off_domain_project",
                "detail": "Target JD does not ask for protein/proteomics/embedding evaluation; omit protein projects and highlight domain-relevant work/projects instead.",
            }
        )
    return violations


def validate_cached_summary(
    summary_text: str,
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> bool:
    """Return True only if a cached tailored_summary satisfies current domain, timezone, and grounding checks."""
    clean = (summary_text or "").strip()
    if not clean:
        return False
    if _check_off_domain_violations(clean, job, profile):
        return False
    if _check_local_timezone_violations(clean, job, profile):
        return False
    if _check_language_violations(clean, profile):
        return False
    if _check_unverified_claims(clean, job, profile):
        return False
    return True


_DISCIPLINE_CLAIM_RE = re.compile(
    r"(?:my\s+(?:background|experience|degree|career|training|expertise)\s+in\s+[^.!?\n]{0,60}?|"
    r"\bas\s+(?:an?\s+)?(?:experienced\s+|senior\s+)?)"
    r"(software\s+engineer(?:ing)?|full[- ]?stack\s+(?:developer|engineer(?:ing)?|development)|"
    r"devops\s+engineer(?:ing)?|front[- ]?end\s+(?:developer|engineer(?:ing)?)|"
    r"back[- ]?end\s+(?:developer|engineer(?:ing)?))\b",
    re.IGNORECASE,
)
_IN_PROGRESS_STATUS_RE = re.compile(
    r"\b(?:in\s+view|in\s+progress|expected|ongoing|current(?:ly)?)\b",
    re.IGNORECASE,
)
_COMPLETED_MASTER_RE = re.compile(
    r"\b(?:with\s+a|holding\s+a|hold\s+a|earned\s+a|completed\s+(?:a|my)|graduated\s+with\s+a|have\s+a)\s+"
    r"(?:master(?:'s)?(?:\s+of)?|m\.?sc\.?)\b",
    re.IGNORECASE,
)
_PURSUING_CUE_RE = re.compile(
    r"\b(?:pursuing|in\s+view|in\s+progress|expected|ongoing|completing)\b",
    re.IGNORECASE,
)
_IN_COUNTRY_LOC_RE = re.compile(
    r"\b(?:work(?:ing)?\s+(?:remotely\s+)?(?:within|from|in)|remotely\s+(?:within|from|in)|"
    r"based\s+in|located\s+in|living\s+in)\s+(?:the\s+)?"
    r"(Germany|Deutschland|France|Spain|Netherlands|Austria|Switzerland|Canada|Australia|"
    r"Poland|Sweden|Ireland|United\s+Kingdom|UK|United\s+States|USA)\b",
    re.IGNORECASE,
)
_COUNTRY_ALIASES = {
    "deutschland": "germany",
    "uk": "united kingdom",
    "usa": "united states",
}


def _check_unverified_claims(
    text: str,
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if not text:
        return []
    violations: list[dict[str, Any]] = []

    corpus_parts = [
        str(profile.get("candidate_summary") or ""),
        json.dumps(profile.get("experience") or [], ensure_ascii=False),
        json.dumps(profile.get("education") or [], ensure_ascii=False),
        json.dumps(profile.get("skills") or [], ensure_ascii=False),
        json.dumps(profile.get("projects") or [], ensure_ascii=False),
        json.dumps(profile.get("claims") or [], ensure_ascii=False),
    ]
    norm_corpus = re.sub(r"[-_]+", " ", " ".join(corpus_parts).lower())

    for m in _DISCIPLINE_CLAIM_RE.finditer(text):
        raw_term = m.group(1).strip()
        norm_term = re.sub(r"[-_]+", " ", raw_term.lower())
        if norm_term.startswith("software engineer"):
            stem = "software engineer"
        elif norm_term.startswith("full stack"):
            stem = "full stack"
        elif norm_term.startswith("devops"):
            stem = "devops"
        elif norm_term.startswith("front end"):
            stem = "front end"
        elif norm_term.startswith("back end"):
            stem = "back end"
        else:
            stem = norm_term
        if stem not in norm_corpus:
            violations.append(
                {
                    "type": "unverified_discipline",
                    "detail": (
                        f"Do not claim a background or title in '{raw_term}' — it is not in Candidate Profile; "
                        "stick strictly to actual roles/skills in Candidate Profile."
                    ),
                }
            )
            break

    sentences = re.split(r"[.!?\n]+", text)
    for ed in (profile.get("education") or []):
        if not isinstance(ed, Mapping):
            continue
        deg = str(ed.get("degree") or "").strip()
        status_blob = f"{ed.get('status', '')} {ed.get('details', '')}".strip()
        if not deg or not _IN_PROGRESS_STATUS_RE.search(status_blob):
            continue
        deg_low = deg.lower()
        if any(tok in deg_low for tok in ("master", "msc", "m.sc", "m.i.t")):
            if any(_COMPLETED_MASTER_RE.search(s) and not _PURSUING_CUE_RE.search(s) for s in sentences):
                violations.append(
                    {
                        "type": "in_progress_degree",
                        "detail": (
                            f"Degree '{deg}' is still in progress ({status_blob}); "
                            "describe it as currently pursuing / expected rather than already held."
                        ),
                    }
                )
                break

    cand_loc = str(profile.get("display_location") or profile.get("location") or "").strip()
    cand_loc_base = re.sub(r"\([^)]*overlap[^)]*\)", "", cand_loc, flags=re.IGNORECASE).lower()
    for m in _IN_COUNTRY_LOC_RE.finditer(text):
        country = m.group(1).strip()
        low = re.sub(r"\s+", " ", country.lower())
        canon = _COUNTRY_ALIASES.get(low, low)
        if low not in cand_loc_base and canon not in cand_loc_base:
            violations.append(
                {
                    "type": "unverified_location",
                    "detail": (
                        f"Do not claim to work from or be located within {country}; "
                        f"state remote availability from '{cand_loc or 'candidate timezone'}'."
                    ),
                }
            )
            break

    return violations


def _rank_experience_entries(
    experience: list[Any],
    job_tokens: set[str],
) -> list[dict[str, Any]]:
    """Return experience copies with highlights ordered by JD relevance and quantified metrics."""
    ranked: list[dict[str, Any]] = []
    for exp in experience:
        if not isinstance(exp, Mapping):
            continue
        item = dict(exp)
        highlights = [str(h).strip() for h in (item.get("highlights") or []) if str(h).strip()]
        if highlights:
            scored_h = sorted(
                enumerate(highlights),
                key=lambda pair: (
                    -_claim_relevance_score(pair[1], job_tokens)[0],
                    -_claim_relevance_score(pair[1], job_tokens)[1],
                    pair[0],
                ),
            )
            item["highlights"] = [h for _, h in scored_h]
        ranked.append(item)
    return ranked


def _filter_profile_for_jd(
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, str]]]:
    """Filter off-domain bio/junk context on non-bio JDs and rank skills, feats, and projects by JD relevance."""
    from services.job_agent.cv_pdf import rank_skills_for_job, select_projects_for_cv

    is_bio = _is_bio_jd(job)
    is_local = _is_local_domestic_job(job, profile)
    clean_desc = _clean_text(str(job.get("description") or ""))
    job_text = f"{job.get('title', '')}\n{job.get('company', '')}\n{clean_desc}"
    job_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9+#.-]+", job_text.lower())
        if len(tok) >= 3
    }

    raw_skills = [str(s).strip() for s in (profile.get("skills") or []) if str(s).strip()]
    if not is_bio:
        non_bio_skills = [
            s for s in raw_skills
            if not _OFF_DOMAIN_BIO_RE.search(s) and not _OFF_DOMAIN_SKILL_RE.search(s)
        ]
        raw_skills = non_bio_skills or raw_skills
    ranked_skills = rank_skills_for_job(raw_skills, job_text)

    raw_projects = [dict(p) for p in (profile.get("projects") or []) if isinstance(p, Mapping)]
    ranked_projects = select_projects_for_cv(
        raw_projects,
        job_text,
        profile_skills=ranked_skills,
        is_bio_jd=is_bio,
        limit=4,
    )

    raw_edu = [dict(ed) for ed in (profile.get("education") or []) if isinstance(ed, Mapping)]
    if not is_bio and raw_edu:
        non_bio_edu = [ed for ed in raw_edu if not _OFF_DOMAIN_BIO_RE.search(json.dumps(ed, ensure_ascii=False))]
        filtered_edu = non_bio_edu or raw_edu
    else:
        filtered_edu = raw_edu

    raw_summary = _clean_claim_id_leaks(str(profile.get("candidate_summary") or ""))
    include_summary = bool(raw_summary) and (is_bio or not _OFF_DOMAIN_BIO_RE.search(raw_summary))

    ranked_experience = _rank_experience_entries(list(profile.get("experience") or [])[:4], job_tokens)

    profile_ctx: dict[str, Any] = {}
    if is_local:
        profile_ctx["same_country_role"] = True
        local_loc = str(profile.get("local_location") or "").strip()
        if local_loc:
            profile_ctx["display_location"] = local_loc
    else:
        display_loc = str(profile.get("display_location") or profile.get("location") or "").strip()
        if display_loc:
            profile_ctx["display_location"] = display_loc
    cand_roles = [
        str(e.get("role") or "").strip()
        for e in ranked_experience
        if str(e.get("role") or "").strip()
    ]
    if cand_roles:
        profile_ctx["candidate_roles"] = cand_roles[:4]
    if include_summary:
        profile_ctx["candidate_summary"] = raw_summary
    profile_ctx["education"] = filtered_edu[:3]
    profile_ctx["skills"] = ranked_skills[:25]
    profile_ctx["experience"] = ranked_experience
    profile_ctx["projects"] = ranked_projects

    claims_list = [{"id": cid, "text": text} for cid, text in extract_profile_claims(dict(profile)).items()]
    if not is_bio and claims_list:
        allow_protein_embed = bool(_EMBEDDING_JD_RE.search(job_text))
        filtered_claims = [
            c for c in claims_list
            if not _OFF_DOMAIN_BIO_RE.search(c["text"])
            and not _JUNK_PROJECT_RE.search(c["text"])
            and (allow_protein_embed or not _OFF_DOMAIN_PROTEIN_RE.search(c["text"]))
        ]
        claims_list = filtered_claims or claims_list

    allow_clinical = is_bio or bool(re.search(r"\b(?:streamlit|shap|health|clinical|medical)\b", job_text, re.I))
    scored_claims = []
    for idx, c in enumerate(claims_list):
        base_score, overlap = _claim_relevance_score(c["text"], job_tokens)
        if c["id"].startswith("work_"):
            base_score += 2
        if not allow_clinical and _OFF_DOMAIN_CLINICAL_RE.search(c["text"]):
            base_score -= 4
        if _METRIC_TOKEN_RE.search(c["text"]):
            base_score += 1
        scored_claims.append((-base_score, -overlap, idx, c))
    scored_claims.sort(key=lambda item: (item[0], item[1], item[2]))
    claims_list = [item[3] for item in scored_claims]

    top_feats = [c["text"] for c in claims_list if not c["id"].startswith("edu_")][:5]
    if top_feats:
        profile_ctx["top_quantified_feats"] = top_feats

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
        "- IDENTITY & HONESTY RULES: Never claim a job title, discipline, or background (e.g. software engineering, full-stack development) not in Candidate Profile; "
        "describe any In View / In progress / Expected degree as currently pursuing; never claim to live/work inside a JD country outside display_location.\n"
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
    outreach_violations.extend(_check_unverified_claims(cleaned_outreach, job, profile))
    outreach_violations.extend(_check_local_timezone_violations(cleaned_outreach, job, profile))
    summary_ctx = f"{allowed_ctx} {_clean_text(str(job.get('description') or ''))[:1000]}"
    summary_violations = (
        check_outreach_grounding(cleaned_summary, [], profile, allowed_context_text=summary_ctx)
        if cleaned_summary
        else []
    )
    if cleaned_summary:
        summary_violations.extend(_check_off_domain_violations(cleaned_summary, job, profile))
        summary_violations.extend(_check_local_timezone_violations(cleaned_summary, job, profile))
        summary_violations.extend(_check_language_violations(cleaned_summary, profile))
        summary_violations.extend(_check_unverified_claims(cleaned_summary, job, profile))
    return valid_bullets, cleaned_outreach, cleaned_summary, bullet_violations, outreach_violations, summary_violations


async def tailor_job_with_grounding(
    job: dict[str, Any],
    profile: dict[str, Any],
    fit: FitExtraction | None,
    client: PrivateLLMClient,
    model: str,
) -> TailorResult:
    """Draft bullets + outreach + LinkedIn query with 1 grounding retry and unverified-bullet drop."""
    extra_body = extra_body_for(model)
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
    from services.job_agent.cv_pdf import rank_skills_for_job

    return rank_skills_for_job(skills, job_text)[:limit]


def fallback_cover_letter(
    job: Mapping[str, Any],
    profile: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a 100%-grounded 3-paragraph cover letter from JD-filtered profile experience, projects, and JD."""
    title = str(job.get("title") or "this role").strip()
    company = str(job.get("company") or "your team").strip()
    desc = _clean_text(str(job.get("description") or ""))
    job_text = f"{title}\n{company}\n{desc}"
    job_tokens = {t for t in re.findall(r"[a-z0-9+#.-]+", job_text.lower()) if len(t) >= 3}

    is_local = _is_local_domestic_job(job, profile)
    profile_ctx, _ = _filter_profile_for_jd(job, profile)

    matched_skills = _select_matching_skills(
        [str(s) for s in (profile_ctx.get("skills") or [])],
        job_text,
        limit=6,
    )
    skills_phrase = ", ".join(matched_skills)

    bullets = fallback_grounded_bullets(dict(job), dict(profile), limit=3)
    cited_ids = list(dict.fromkeys(cid for b in bullets for cid in b.source_claim_ids))

    experience = list(profile_ctx.get("experience") or [])
    exp_line = ""
    if experience:
        def _exp_score(exp: Mapping[str, Any]) -> tuple[int, int]:
            blob = f"{exp.get('role', '')} {exp.get('company', '')} {' '.join(exp.get('highlights') or [])}".lower()
            return _claim_relevance_score(blob, job_tokens)

        best_exp = max(experience, key=_exp_score)
        exp_role = str(best_exp.get("role") or "").strip()
        exp_co = str(best_exp.get("company") or "").strip()
        exp_highlights = [str(h).strip() for h in (best_exp.get("highlights") or []) if str(h).strip()]
        role_ctx = " at ".join(p for p in (exp_role, exp_co) if p)
        if exp_highlights:
            top_h = exp_highlights[0]
            if role_ctx and len(top_h) > 1:
                exp_line = f"In my work as {role_ctx}, I {top_h[0].lower() + top_h[1:]}"
            else:
                exp_line = top_h
            if len(exp_highlights) > 1 and _METRIC_TOKEN_RE.search(exp_highlights[1]):
                second_h = exp_highlights[1].rstrip(".")
                exp_line = f"{exp_line.rstrip('.')}. I also {second_h[0].lower() + second_h[1:]}"
    if not exp_line and bullets:
        exp_line = bullets[0].text

    projects = list(profile_ctx.get("projects") or [])
    proj_line = ""
    if projects:
        best_proj = projects[0]
        p_name = str(best_proj.get("name") or "").strip()
        p_highlights = [str(h).strip() for h in (best_proj.get("highlights") or []) if str(h).strip()]
        p_detail = p_highlights[0] if p_highlights else str(best_proj.get("summary") or "").strip()
        if p_name and p_detail:
            proj_line = (
                f"Additionally, on {p_name}, I {p_detail[0].lower() + p_detail[1:]}"
                if len(p_detail) > 1
                else f"Additionally, on {p_name}: {p_detail}"
            )
        elif p_detail:
            proj_line = p_detail
    if not proj_line and len(bullets) > 1:
        proj_line = bullets[1].text

    display_loc = str(profile_ctx.get("display_location") or "").strip()
    if is_local and ("utc+" in display_loc.lower() or "gmt+" in display_loc.lower() or "overlap" in display_loc.lower()):
        display_loc = ""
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
        str(profile_ctx.get("candidate_summary") or "I bring hands-on experience delivering production data and ML workflows.")
    )
    loc_intro = f"Based in {display_loc}, I " if display_loc else "I "
    p3 = (
        f"{loc_intro}would welcome the opportunity to contribute to {company} "
        f"in the {title} role and discuss how my analytical and machine learning experience can support your goals."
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
    user_instructions: str = "",
) -> dict[str, Any]:
    """Generate a tailored, claim-grounded cover letter from CV/profile and JD with deterministic fallback."""
    src_env = env if env is not None else os.environ
    llm_url = (src_env.get("PRIVATE_LLM_URL") or src_env.get("OPENAI_BASE_URL") or "").strip()
    llm_key = (src_env.get("PRIVATE_LLM_API_KEY") or src_env.get("OPENAI_API_KEY") or "").strip()
    claims_map = extract_profile_claims(dict(profile))
    if not claims_map or (llm_client is None and (not llm_url or not llm_key)):
        return fallback_cover_letter(job, profile)

    resolved_model = (
        model or src_env.get("PRIVATE_LLM_MODEL") or src_env.get("OPENAI_MODEL") or "Qwen/Qwen3-14B-AWQ"
    ).strip()
    company = str(job.get("company") or "").strip()
    title = str(job.get("title") or "").strip()
    location = str(job.get("location") or "").strip()
    clean_desc = _clean_text(str(job.get("description") or ""))[:3500]
    is_local = _is_local_domestic_job(job, profile)
    profile_ctx, claims_list = _filter_profile_for_jd(job, profile)
    display_loc = str(profile_ctx.get("display_location") or "").strip()
    allowed_ctx = f"{company} {title} {display_loc} {clean_desc[:1000]}"

    lang = _candidate_language(profile)
    p3_rule = (
        "  3. Confident closing expressing enthusiasm for the team/company and readiness to contribute. "
        "This is a local/same-country role — DO NOT mention UTC/GMT offsets, timezones, or remote overlap."
        if is_local
        else "  3. Work readiness (referencing display_location if provided) and polite call to action."
    )
    loc_honesty = (
        "never invent a different city/country outside display_location and never mention UTC/GMT timezones."
        if is_local
        else "never claim to live or work inside the job's country if different from display_location — state remote availability from display_location."
    )
    system = (
        "Write a tailored, high-impact professional cover letter in strict JSON matching CoverLetterDraft.\n"
        f"- LANGUAGE RULE: Write ALL output text (greeting, paragraphs, closing) strictly in {lang}, even if the job description is in another language.\n"
        "- Ground the letter strictly in the candidate's CV/profile experience, projects, skills, and the job description.\n"
        "- Avoid generic AI clichés (do NOT start with 'As someone with a strong academic foundation', 'Throughout my career, I have honed my skills', or 'I am writing to express my interest').\n"
        "- Write 3 concise, high-signal paragraphs (~220-320 words total):\n"
        "  1. Lead directly with the candidate's strongest JD-aligned role, core technical stack, and fit for the company's specific mission/values/product from the JD (mention an in-progress AI Master's only if relevant; omit unrelated degrees).\n"
        "  2. Cite at least 2 concrete, quantified work achievements from top_quantified_feats / Verified candidate claims (prioritizing relevant work experience such as SQL/Power BI reporting, anomaly/fault automation, and campaign/retention analytics over unrelated side projects) mapped directly to the JD's core responsibilities.\n"
        f"{p3_rule}\n"
        "- STRICT ZERO-FABRICATION NUMBER RULE: NEVER write any digit, number, or percentage (0-9, %) "
        "unless that exact token appears verbatim in Verified candidate claims, display_location, or the job description/title/company.\n"
        "- RELEVANCE FILTER: Mention only skills, experience, projects, degrees, and domain backgrounds that directly reinforce the target JD. Omit unrelated academic majors, degrees, or prior industries/domains that the JD does not ask for.\n"
        f"- IDENTITY & HONESTY RULES: Never claim a job title, discipline, or background (e.g. software engineering, full-stack development) not in Candidate Profile; describe any In View / In progress / Expected degree as currently pursuing (never already held); {loc_honesty}\n"
        "- Cite all claim IDs used in source_claim_ids.\n"
        "- NEVER include claim IDs, the phrase 'claim_id', or phone numbers anywhere in the letter."
    )

    owns_llm = llm_client is None
    client = llm_client or PrivateLLMClient(base_url=llm_url, api_key=llm_key, max_concurrency=2)
    retry_feedback: str | None = None
    clean_instructions = (user_instructions or "").strip()[:600]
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
            if clean_instructions:
                user_parts.append(
                    "User focus / instructions (follow these preferences while strictly obeying all grounding, honesty, and zero-fabrication rules):\n"
                    + clean_instructions
                )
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
                    extra_body=extra_body_for(resolved_model),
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
            violations.extend(_check_local_timezone_violations(joined, job, profile))
            violations.extend(_check_language_violations(joined, profile))
            violations.extend(_check_unverified_claims(joined, job, profile))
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
    skills = [str(s).strip() for s in (profile_ctx.get("skills") or [])[:5] if str(s).strip()]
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
    user_instructions: str = "",
) -> str:
    """Generate a tailored, claim-grounded 2-3 sentence CV Professional Summary with deterministic fallback."""
    src_env = env if env is not None else os.environ
    llm_url = (src_env.get("PRIVATE_LLM_URL") or src_env.get("OPENAI_BASE_URL") or "").strip()
    llm_key = (src_env.get("PRIVATE_LLM_API_KEY") or src_env.get("OPENAI_API_KEY") or "").strip()
    is_local = _is_local_domestic_job(job, profile)
    profile_ctx, claims_list = _filter_profile_for_jd(job, profile)
    if not claims_list or (llm_client is None and (not llm_url or not llm_key)):
        return fallback_tailored_summary(job, profile)

    resolved_model = (
        model or src_env.get("PRIVATE_LLM_MODEL") or src_env.get("OPENAI_MODEL") or "Qwen/Qwen3-14B-AWQ"
    ).strip()
    company = str(job.get("company") or "").strip()
    title = str(job.get("title") or "").strip()
    display_loc = str(profile_ctx.get("display_location") or "").strip()
    clean_desc = _clean_text(str(job.get("description") or ""))[:2500]
    allowed_ctx = f"{company} {title} {display_loc} {clean_desc[:1000]}"

    lang = _candidate_language(profile)
    tz_rule = "- LOCAL ROLE: Do NOT mention UTC/GMT offsets, timezones, or remote overlap." if is_local else ""
    system = (
        "Write a concise 2-3 sentence CV Professional Summary tailored to this JD in strict JSON matching TailoredSummaryDraft.\n"
        f"- LANGUAGE RULE: Write tailored_summary strictly in {lang}, even if the job description is in another language.\n"
        "- Lead with the candidate's strongest JD-aligned role, quantified impact from top_quantified_feats, and matching technical skills (e.g., SQL, Python, Power BI, ML systems).\n"
        "- Ground strictly in Candidate Profile and Verified candidate claims.\n"
        "- STRICT ZERO-FABRICATION NUMBER RULE: NEVER write any digit, number, or percentage (0-9, %) "
        "unless that exact token appears verbatim in Verified candidate claims or the job description/title/company.\n"
        "- RELEVANCE FILTER: Highlight only skills, experience, projects, degrees, and domains that directly reinforce the target JD — omit unrelated academic majors/degrees or prior domains.\n"
        "- IDENTITY & HONESTY RULES: Never claim a title/discipline (e.g. software engineering, full-stack development) not in Candidate Profile; describe any In View / In progress / Expected degree as currently pursuing; never claim to be located inside a foreign JD country.\n"
        f"- NEVER include claim IDs, 'claim_id', or phone numbers. {tz_rule}"
    )

    owns_llm = llm_client is None
    client = llm_client or PrivateLLMClient(base_url=llm_url, api_key=llm_key, max_concurrency=2)
    retry_feedback: str | None = None
    clean_instructions = (user_instructions or "").strip()[:500]
    try:
        for attempt in range(2):
            user_parts = [
                f"Company: {company}",
                f"Target Role: {title}",
                f"Job Description:\n{clean_desc}",
                f"Candidate Profile:\n{json.dumps(profile_ctx, ensure_ascii=False)}",
                f"Verified candidate claims (ONLY source of metrics/facts):\n{json.dumps(claims_list, ensure_ascii=False)}",
            ]
            if clean_instructions:
                user_parts.append(
                    "User focus / instructions (follow while obeying all grounding and zero-fabrication rules):\n"
                    + clean_instructions
                )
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
                    extra_body=extra_body_for(resolved_model),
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
            violations.extend(_check_local_timezone_violations(summary_text, job, profile))
            violations.extend(_check_language_violations(summary_text, profile))
            violations.extend(_check_unverified_claims(summary_text, job, profile))
            if not violations and summary_text:
                return summary_text
            if attempt == 0:
                retry_feedback = "; ".join(v["detail"] for v in violations[:6])
    finally:
        if owns_llm:
            await client.aclose()

    return fallback_tailored_summary(job, profile)
