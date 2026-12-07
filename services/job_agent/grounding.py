from __future__ import annotations

import re
from typing import Any

from services.job_agent.schemas import GroundedBullet, GroundedDraft

NUMBER_RE = re.compile(r"\d+(?:\.\d+)?%?")
_CONVERSATIONAL_TIME_RE = re.compile(r"\b\d+\s*-?\s*min(?:ute)?s?\b", re.IGNORECASE)


def extract_profile_claims(profile: dict[str, Any]) -> dict[str, str]:
    """Build {claim_id: claim_text} map from profile.json."""
    claims_raw = profile.get("claims", [])
    claim_map: dict[str, str] = {}
    if isinstance(claims_raw, dict):
        for cid, text in claims_raw.items():
            claim_map[str(cid)] = str(text)
    elif isinstance(claims_raw, list):
        for entry in claims_raw:
            if isinstance(entry, dict) and entry.get("id") and entry.get("text"):
                claim_map[str(entry["id"])] = str(entry["text"])
    return claim_map


def check_grounding(
    drafts: list[GroundedDraft | None],
    profile: dict[str, Any],
) -> dict[str, Any]:
    """Verify every cited source_claim_id exists and every bullet number/percentage appears in cited claims."""
    claims = extract_profile_claims(profile)
    violations: list[dict[str, Any]] = []
    total_bullets = 0

    for draft_idx, draft in enumerate(drafts):
        if draft is None:
            violations.append(
                {
                    "draft_index": draft_idx,
                    "bullet_index": None,
                    "type": "invalid_draft",
                    "detail": "Draft failed schema validation or was missing.",
                }
            )
            continue

        for bullet_idx, bullet in enumerate(draft.bullets):
            total_bullets += 1
            cited_texts: list[str] = []
            for cid in bullet.source_claim_ids:
                if cid not in claims:
                    violations.append(
                        {
                            "draft_index": draft_idx,
                            "bullet_index": bullet_idx,
                            "type": "unknown_claim_id",
                            "detail": f"Claim ID '{cid}' does not exist in profile.",
                        }
                    )
                else:
                    cited_texts.append(claims[cid])

            allowed_numbers = set(NUMBER_RE.findall(" ".join(cited_texts)))
            for num in NUMBER_RE.findall(bullet.text):
                if num not in allowed_numbers:
                    violations.append(
                        {
                            "draft_index": draft_idx,
                            "bullet_index": bullet_idx,
                            "type": "invented_number",
                            "detail": f"Number '{num}' not found in cited claims {bullet.source_claim_ids}.",
                        }
                    )

    fabrication_count = len(violations)
    return {
        "total_drafts": len(drafts),
        "total_bullets": total_bullets,
        "fabrication_count": fabrication_count,
        "violations": violations,
        "passed": len(drafts) > 0 and total_bullets > 0 and fabrication_count == 0,
    }


def filter_grounded_bullets(
    bullets: list[GroundedBullet],
    profile: dict[str, Any],
) -> tuple[list[GroundedBullet], list[dict[str, Any]]]:
    """Return only bullets that pass deterministic grounding, plus all violations found."""
    valid: list[GroundedBullet] = []
    all_violations: list[dict[str, Any]] = []
    for idx, bullet in enumerate(bullets):
        res = check_grounding([GroundedDraft(bullets=[bullet])], profile)
        if res["fabrication_count"] == 0:
            valid.append(bullet)
        else:
            for v in res["violations"]:
                all_violations.append({**v, "bullet_index": idx})
    return valid, all_violations


def check_outreach_grounding(
    message: str,
    claim_ids: list[str],
    profile: dict[str, Any],
    allowed_context_text: str = "",
) -> list[dict[str, Any]]:
    """Verify cited outreach claim IDs exist and all numbers trace to cited/profile claims or job context."""
    claims = extract_profile_claims(profile)
    violations: list[dict[str, Any]] = []
    cited_texts: list[str] = []

    for cid in claim_ids:
        if cid not in claims:
            violations.append(
                {
                    "type": "unknown_claim_id",
                    "detail": f"Outreach claim ID '{cid}' does not exist in profile.",
                }
            )
        else:
            cited_texts.append(claims[cid])

    source_texts = list(claims.values()) if claims else cited_texts
    allowed_numbers = set(NUMBER_RE.findall(" ".join(source_texts)))
    if allowed_context_text:
        allowed_numbers.update(NUMBER_RE.findall(allowed_context_text))

    scrubbed_message = _CONVERSATIONAL_TIME_RE.sub(" ", message)
    for num in NUMBER_RE.findall(scrubbed_message):
        if num not in allowed_numbers:
            violations.append(
                {
                    "type": "invented_number",
                    "detail": f"Outreach number '{num}' not found in cited claims {claim_ids}.",
                }
            )
    return violations
