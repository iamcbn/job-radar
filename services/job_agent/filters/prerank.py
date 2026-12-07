from __future__ import annotations

import json
import math
import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from services.job_agent.agents.comp_router import is_path_c_job
from services.job_agent.db import connect, init_db
from services.job_agent.filters.rules import TargetingConfig, apply_rules, is_local_location

MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_HTML_TAG_RE = re.compile(r"<[^>]+>")
_TOKEN_RE = re.compile(r"[a-z0-9+#.-]+")
_MODEL_CACHE: dict[str, Any] = {}


def has_sentence_transformers() -> bool:
    """Return True when sentence_transformers is importable in the active environment."""
    try:
        import sentence_transformers  # noqa: F401

        return True
    except ImportError:
        return False


def get_model(model_name: str = MINILM_MODEL) -> Any:
    """Lazy-load and cache SentenceTransformer on CPU."""
    if model_name not in _MODEL_CACHE:
        from sentence_transformers import SentenceTransformer

        _MODEL_CACHE[model_name] = SentenceTransformer(model_name, device="cpu")
    return _MODEL_CACHE[model_name]


def build_anchors(profile: dict[str, Any]) -> list[str]:
    """Build short track anchor queries from profile.json."""
    anchors: list[str] = []
    for tier in profile.get("positioning_tiers", []):
        query = (tier.get("anchor_query") or "").strip()
        if query:
            anchors.append(query)
        else:
            roles = ", ".join(tier.get("target_roles", []))
            if roles:
                anchors.append(f"{tier.get('name', '')}: {roles}".strip(": "))
    if not anchors:
        skills = ", ".join(profile.get("skills", [])[:12])
        summary = profile.get("candidate_summary", "Data Scientist ML Engineer")
        anchors.append(f"{summary}. Skills: {skills}".strip())
    return anchors


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _clean_snippet(text: str, limit: int = 2000) -> str:
    return " ".join(_HTML_TAG_RE.sub(" ", text).split())[:limit]


def _build_priority_regex(profile: dict[str, Any]) -> re.Pattern[str] | None:
    sectors = [str(s).strip() for s in profile.get("priority_sectors", []) if str(s).strip()]
    if not sectors:
        return None
    parts = [re.escape(s).replace(r"\ ", r"\s+") for s in sectors]
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.IGNORECASE)


def _tokenize(text: str) -> Counter[str]:
    return Counter(tok for tok in _TOKEN_RE.findall(text.lower()) if len(tok) >= 2)


def _keyword_cosine_scores(anchors: list[str], job_texts: list[str]) -> list[float]:
    """Pure-Python TF-IDF-weighted cosine similarity fallback when embeddings are unavailable."""
    if not anchors or not job_texts:
        return [0.0] * len(job_texts)
    anchor_vecs = [_tokenize(a) for a in anchors]
    job_vecs = [_tokenize(t) for t in job_texts]

    doc_count = len(job_vecs) + len(anchor_vecs)
    df: Counter[str] = Counter()
    for vec in anchor_vecs + job_vecs:
        for term in vec:
            df[term] += 1
    idf = {term: math.log((1.0 + doc_count) / (1.0 + freq)) + 1.0 for term, freq in df.items()}

    def _tfidf_norm(vec: Counter[str]) -> tuple[dict[str, float], float]:
        weighted = {term: cnt * idf.get(term, 1.0) for term, cnt in vec.items()}
        norm = math.sqrt(sum(v * v for v in weighted.values())) or 1.0
        return weighted, norm

    norm_anchors = [_tfidf_norm(v) for v in anchor_vecs]
    scores: list[float] = []
    for jv in job_vecs:
        jw, jn = _tfidf_norm(jv)
        best = 0.0
        for aw, an in norm_anchors:
            dot = sum(val * aw.get(term, 0.0) for term, val in jw.items())
            sim = dot / (jn * an)
            if sim > best:
                best = sim
        scores.append(best)
    return scores


def rank_jobs(
    jobs: list[dict[str, Any]],
    profile: dict[str, Any],
    company_sectors: dict[str, str] | None = None,
    model: Any = None,
    now: datetime | None = None,
    *,
    use_embeddings: bool = True,
) -> list[tuple[dict[str, Any], float]]:
    """Score eligible jobs by max MiniLM (or pure-Python TF-IDF fallback) cosine + sector/freshness boosts."""
    if not jobs:
        return []

    now = now or datetime.now(timezone.utc)
    anchors = build_anchors(profile)
    priority_sectors = {str(s).lower() for s in profile.get("priority_sectors", [])}
    priority_re = _build_priority_regex(profile)
    sector_map = {k.lower().strip(): v.lower() for k, v in (company_sectors or {}).items()}

    job_texts = []
    snippets = []
    for job in jobs:
        snippet = _clean_snippet(job.get("description") or "")
        snippets.append(snippet)
        job_texts.append(f"{job.get('title', '')}\n{snippet}".strip())

    embedder = model
    if embedder is None and use_embeddings and has_sentence_transformers():
        embedder = get_model()

    if embedder is not None:
        anchor_embs = embedder.encode(anchors, normalize_embeddings=True, show_progress_bar=False)
        job_embs = embedder.encode(job_texts, normalize_embeddings=True, show_progress_bar=False)
        max_sims = [float(x) for x in (job_embs @ anchor_embs.T).max(axis=1)]
    else:
        max_sims = _keyword_cosine_scores(anchors, job_texts)

    scored: list[tuple[dict[str, Any], float]] = []
    for idx, job in enumerate(jobs):
        score = float(max_sims[idx])
        company_key = (job.get("company") or "").lower().strip()
        company_sector = sector_map.get(company_key, "")

        if company_sector in priority_sectors or (
            priority_re is not None and priority_re.search(f"{job.get('title', '')} {snippets[idx]}")
        ):
            score += 0.05

        pub_dt = _parse_iso(job.get("published_at")) or _parse_iso(job.get("created_at"))
        if pub_dt is not None and timedelta(hours=-1) <= (now - pub_dt) <= timedelta(hours=48):
            score += 0.03

        scored.append((job, round(score, 4)))

    scored.sort(key=lambda item: item[1], reverse=True)
    return scored


def filter_and_prerank(
    db_path: str = "./data/job_agent.db",
    profile_path: str = "./config/profile.json",
    top_k: int = 40,
    local_quota: int = 10,
    path_c_quota: int = 5,
    max_per_company: int = 5,
    now: datetime | None = None,
    model: Any = None,
    use_embeddings: bool = True,
) -> dict[str, Any]:
    """Run Stage 2 deterministic rules + semantic/keyword pre-ranker on unseen SQLite jobs."""
    init_db(db_path)
    profile = json.loads(Path(profile_path).read_text(encoding="utf-8"))
    targeting_cfg = TargetingConfig.from_profile(profile)

    conn = connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT j.id, j.source, j.external_id, j.url, j.company, j.title,
                   j.location, j.is_remote, j.description, j.published_at,
                   j.created_at, COALESCE(s.repost_count, 0) AS repost_count
            FROM jobs j
            LEFT JOIN job_snapshots s ON j.id = s.job_id
            WHERE j.auth_tag IS NULL
            ORDER BY j.id
            """
        ).fetchall()
        company_sectors = {
            r["name"]: r["sector"]
            for r in conn.execute("SELECT name, sector FROM companies").fetchall()
        }

        unseen = [dict(r) for r in rows]
        eligible_jobs: list[dict[str, Any]] = []
        ineligible_updates: list[tuple[str, str, int]] = []

        for job in unseen:
            res = apply_rules(
                title=job["title"],
                location=job["location"],
                description=job["description"],
                is_remote=bool(job["is_remote"]),
                config=targeting_cfg,
            )
            job["_auth_tag"] = res.auth_tag
            job["_flags_json"] = json.dumps(res.rule_flags)
            if res.eligible:
                eligible_jobs.append(job)
            else:
                ineligible_updates.append((res.auth_tag, job["_flags_json"], job["id"]))

        if ineligible_updates:
            conn.executemany(
                """
                UPDATE jobs
                SET auth_tag = ?, rule_flags = ?, eligible = 0,
                    prerank_score = NULL, shortlisted = 0
                WHERE id = ?
                """,
                ineligible_updates,
            )

        ranked = rank_jobs(
            eligible_jobs,
            profile=profile,
            company_sectors=company_sectors,
            model=model,
            now=now,
            use_embeddings=use_embeddings,
        )

        # Reserve configured local slots and Path C fellowship slots inside top_k, then cap per-company dominance.
        shortlisted_ids: set[int] = set()
        company_counts: dict[str, int] = {}
        k_limit = max(0, top_k)
        local_cap = min(max(0, local_quota), k_limit) if targeting_cfg.local_locations else 0

        for job, _ in ranked:
            if len(shortlisted_ids) >= local_cap:
                break
            if is_local_location(
                job.get("location") or "",
                job.get("title") or "",
                targeting_cfg.local_locations,
            ):
                jid = int(job["id"])
                comp = (job.get("company") or "").strip().lower()
                shortlisted_ids.add(jid)
                company_counts[comp] = company_counts.get(comp, 0) + 1

        path_c_cap = min(k_limit, len(shortlisted_ids) + max(0, path_c_quota))
        for job, _ in ranked:
            if len(shortlisted_ids) >= path_c_cap:
                break
            jid = int(job["id"])
            if jid in shortlisted_ids or not is_path_c_job(job):
                continue
            comp = (job.get("company") or "").strip().lower()
            shortlisted_ids.add(jid)
            company_counts[comp] = company_counts.get(comp, 0) + 1

        for job, _ in ranked:
            if len(shortlisted_ids) >= k_limit:
                break
            jid = int(job["id"])
            if jid in shortlisted_ids:
                continue
            comp = (job.get("company") or "").strip().lower()
            if max_per_company > 0 and company_counts.get(comp, 0) >= max_per_company:
                continue
            shortlisted_ids.add(jid)
            company_counts[comp] = company_counts.get(comp, 0) + 1

        for job, _ in ranked:
            if len(shortlisted_ids) >= k_limit:
                break
            shortlisted_ids.add(int(job["id"]))

        eligible_updates: list[tuple[str, str, float, int, int]] = []
        preview_local: list[dict[str, Any]] = []
        preview_short: list[dict[str, Any]] = []
        preview_rest: list[dict[str, Any]] = []
        for job, score in ranked:
            jid = int(job["id"])
            is_shortlisted = 1 if jid in shortlisted_ids else 0
            eligible_updates.append(
                (job["_auth_tag"], job["_flags_json"], score, is_shortlisted, job["id"])
            )
            item = {
                "id": job["id"],
                "title": job["title"],
                "company": job["company"],
                "url": job["url"],
                "auth_tag": job["_auth_tag"],
                "prerank_score": score,
                "repost_count": job["repost_count"],
            }
            if is_shortlisted and is_local_location(
                job.get("location") or "",
                job.get("title") or "",
                targeting_cfg.local_locations,
            ):
                preview_local.append(item)
            elif is_shortlisted:
                preview_short.append(item)
            else:
                preview_rest.append(item)
        top10 = (preview_local + preview_short + preview_rest)[:10]

        if eligible_updates:
            conn.executemany(
                """
                UPDATE jobs
                SET auth_tag = ?, rule_flags = ?, eligible = 1,
                    prerank_score = ?, shortlisted = ?
                WHERE id = ?
                """,
                eligible_updates,
            )

        conn.commit()
    finally:
        conn.close()

    return {
        "scanned": len(unseen),
        "eligible": len(eligible_jobs),
        "discarded": len(ineligible_updates),
        "shortlisted": len(shortlisted_ids),
        "top10": top10,
    }


def format_preview_embed(top10: list[dict[str, Any]], stats: dict[str, Any]) -> dict[str, Any]:
    """Format a compact Discord embed for the Top-10 CPU pre-ranked preview."""
    lines: list[str] = []
    for idx, job in enumerate(top10[:10], start=1):
        entry = (
            f"{idx}. **{job['title']}** — {job['company']}\n"
            f"`{job['auth_tag']}` | score `{job['prerank_score']:.4f}` | "
            f"reposts `{job['repost_count']}` | [Apply]({job['url']})"
        )
        if sum(len(line) + 1 for line in lines) + len(entry) > 3950:
            break
        lines.append(entry)

    return {
        "title": "Top-10 Unscored Preview (CPU Pre-Rank)",
        "description": "\n".join(lines) or "No eligible jobs found in this batch.",
        "color": 0x2B90D9,
        "footer": {
            "text": (
                f"Scanned {stats['scanned']} | Eligible {stats['eligible']} | "
                f"Discarded {stats['discarded']} | Shortlisted {stats['shortlisted']}"
            )
        },
    }
