from __future__ import annotations

import os
import re
from typing import Any, Callable, Mapping

from services.job_agent.agents.comp_router import ROUTE_PATH_B, ROUTE_PATH_C
from services.job_agent.agents.tailor_agent import (
    _clean_claim_id_leaks,
    fallback_grounded_bullets,
)

_GRAD_OR_FELLOW_RE = re.compile(
    r"\b(?:intern|internship|student\s+researcher|graduate|trainee|fellow|fellowship|scholar|residency)\b",
    re.IGNORECASE,
)

# Pure-Python PDF 1.4 with Helvetica base fonts (zero native PDF binary dependencies).

_PAGE_WIDTH = 612.0
_PAGE_HEIGHT = 792.0
_MARGIN_X = 48.0
_MARGIN_TOP = 50.0
_MARGIN_BOTTOM = 50.0
_CONTENT_WIDTH = _PAGE_WIDTH - 2 * _MARGIN_X

_UNICODE_MAP = str.maketrans(
    {
        "\u2014": "-",
        "\u2013": "-",
        "\u2212": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u2192": "->",
        "\u00a0": " ",
        "\u2026": "...",
    }
)


def _normalize_ascii(text: str) -> str:
    cleaned = _clean_claim_id_leaks(text or "").translate(_UNICODE_MAP)
    return cleaned.encode("latin-1", errors="replace").decode("latin-1")


def _pdf_escape(text: str) -> str:
    return (
        _normalize_ascii(text)
        .replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def _approx_char_width(ch: str, font_size: float, bold: bool = False) -> float:
    if ch in "ilI.,;:'!|":
        factor = 0.28
    elif ch in "fjrt()[]- ":
        factor = 0.34
    elif ch in "mwMW@#%&":
        factor = 0.78
    elif ch.isupper():
        factor = 0.66
    else:
        factor = 0.52
    if bold:
        factor *= 1.07
    return factor * font_size


def _text_width(text: str, font_size: float, bold: bool = False) -> float:
    return sum(_approx_char_width(ch, font_size, bold) for ch in text)


def _wrap_text(text: str, max_width: float, font_size: float, bold: bool = False) -> list[str]:
    norm = " ".join(_normalize_ascii(text).split())
    if not norm:
        return []
    lines: list[str] = []
    current = ""
    for word in norm.split(" "):
        candidate = word if not current else f"{current} {word}"
        if _text_width(candidate, font_size, bold) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
                current = word
            else:
                chunk = ""
                for ch in word:
                    if _text_width(chunk + ch, font_size, bold) <= max_width:
                        chunk += ch
                    else:
                        if chunk:
                            lines.append(chunk)
                        chunk = ch
                current = chunk
    if current:
        lines.append(current)
    return lines


def build_tailored_cv_filename(company: str, title: str, job_id: int | None = None) -> str:
    """Build a clean ASCII PDF filename such as CV_PostHog_AI_Research_Engineer.pdf."""
    co_part = re.sub(r"[^A-Za-z0-9]+", "_", _normalize_ascii(company)).strip("_") or "Company"
    role_part = re.sub(r"[^A-Za-z0-9]+", "_", _normalize_ascii(title)).strip("_") or "Role"
    stem = f"CV_{co_part[:24]}_{role_part[:42]}".strip("_")
    if not stem or stem == "CV":
        stem = f"CV_Job_{job_id or 'Draft'}"
    return f"{stem[:76]}.pdf"


def rank_skills_for_job(skills: list[str], job_text: str) -> list[str]:
    """Stable-sort candidate skills so JD-matching skills appear first without inventing skills."""
    haystack = (job_text or "").lower()
    tokens = set(re.findall(r"[a-z0-9+#.-]+", haystack))
    matched: list[str] = []
    other: list[str] = []
    for raw in skills:
        skill = str(raw).strip()
        if not skill:
            continue
        parts = [p.strip().lower() for p in re.split(r"[/,()]+", skill) if p.strip()]
        is_hit = any(
            (part in haystack if len(part) >= 3 else part in tokens)
            for part in parts
        )
        if is_hit:
            matched.append(skill)
        else:
            other.append(skill)
    return matched + other


def _rank_items_by_overlap(
    items: list[Any],
    text_fn: Callable[[Any], str],
    job_text: str,
) -> list[Any]:
    job_tokens = {
        tok
        for tok in re.findall(r"[a-z0-9+#.-]+", (job_text or "").lower())
        if len(tok) >= 3
    }
    scored: list[tuple[int, int, Any]] = []
    for idx, item in enumerate(items):
        item_tokens = set(re.findall(r"[a-z0-9+#.-]+", text_fn(item).lower()))
        scored.append((-len(job_tokens & item_tokens), idx, item))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [item for _, _, item in scored]


class _PdfCanvas:
    def __init__(self) -> None:
        self.pages: list[list[str]] = [[]]
        self.y = _PAGE_HEIGHT - _MARGIN_TOP

    def _ops(self) -> list[str]:
        return self.pages[-1]

    def ensure_space(self, needed: float) -> None:
        if self.y - needed < _MARGIN_BOTTOM:
            self.pages.append([])
            self.y = _PAGE_HEIGHT - _MARGIN_TOP

    def draw_text(
        self,
        text: str,
        x: float,
        font_size: float,
        bold: bool = False,
        gray: float = 0.08,
    ) -> None:
        font_ref = "/F2" if bold else "/F1"
        escaped = _pdf_escape(text)
        self._ops().append(
            f"BT {font_ref} {font_size:.1f} Tf {gray:.2f} g 1 0 0 1 {x:.2f} {self.y:.2f} Tm ({escaped}) Tj ET"
        )

    def draw_wrapped(
        self,
        text: str,
        *,
        x: float = _MARGIN_X,
        max_width: float = _CONTENT_WIDTH,
        font_size: float = 9.5,
        leading: float = 13.0,
        bold: bool = False,
        gray: float = 0.12,
    ) -> None:
        for line in _wrap_text(text, max_width, font_size, bold=bold):
            self.ensure_space(leading)
            self.draw_text(line, x, font_size, bold=bold, gray=gray)
            self.y -= leading

    def draw_bullet(
        self,
        text: str,
        *,
        font_size: float = 9.5,
        leading: float = 13.0,
    ) -> None:
        indent_x = _MARGIN_X + 10.0
        lines = _wrap_text(text, _CONTENT_WIDTH - 10.0, font_size, bold=False)
        for idx, line in enumerate(lines):
            self.ensure_space(leading)
            if idx == 0:
                self.draw_text("-", _MARGIN_X + 2.0, font_size, bold=True, gray=0.15)
            self.draw_text(line, indent_x, font_size, bold=False, gray=0.12)
            self.y -= leading

    def section_header(self, title: str) -> None:
        self.y -= 5.0
        self.ensure_space(24.0)
        self.draw_text(title.upper(), _MARGIN_X, 10.5, bold=True, gray=0.10)
        line_y = self.y - 3.5
        self._ops().append(
            f"0.72 G 0.6 w {_MARGIN_X:.2f} {line_y:.2f} m {_PAGE_WIDTH - _MARGIN_X:.2f} {line_y:.2f} l S 0 G"
        )
        self.y -= 15.0

    def to_bytes(self) -> bytes:
        page_count = len(self.pages)
        # Objects: 1=Catalog, 2=Pages, 3=Helvetica, 4=Helvetica-Bold, then (Page, Content) pairs
        objects: list[bytes] = [b""] * (4 + page_count * 2)
        kid_refs = " ".join(f"{5 + i * 2} 0 R" for i in range(page_count))
        objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
        objects[1] = f"<< /Type /Pages /Kids [{kid_refs}] /Count {page_count} >>".encode("ascii")
        objects[2] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
        objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"

        for i, ops in enumerate(self.pages):
            page_obj_idx = 4 + i * 2
            content_obj_idx = page_obj_idx + 1
            stream_bytes = "\n".join(ops).encode("latin-1", errors="replace")
            objects[page_obj_idx] = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {int(_PAGE_WIDTH)} {int(_PAGE_HEIGHT)}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> "
                f"/Contents {content_obj_idx + 1} 0 R >>"
            ).encode("ascii")
            objects[content_obj_idx] = (
                f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
                + stream_bytes
                + b"\nendstream"
            )

        out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
        offsets: list[int] = [0]
        for idx, body in enumerate(objects, start=1):
            offsets.append(len(out))
            out.extend(f"{idx} 0 obj\n".encode("ascii"))
            out.extend(body)
            out.extend(b"\nendobj\n")

        xref_pos = len(out)
        out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
        out.extend(b"0000000000 65535 f \n")
        for off in offsets[1:]:
            out.extend(f"{off:010d} 00000 n \n".encode("ascii"))
        out.extend(
            (
                f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
                f"startxref\n{xref_pos}\n%%EOF\n"
            ).encode("ascii")
        )
        return bytes(out)


def generate_tailored_cv_pdf(
    job_record: dict[str, Any],
    profile: dict[str, Any],
    env: Mapping[str, str] | None = None,
) -> bytes:
    """Render an ATS-friendly single-column tailored CV PDF from verified profile data + job draft."""
    src_env = env if env is not None else os.environ
    title = str(job_record.get("title") or "").strip()
    company = str(job_record.get("company") or "").strip()
    job_text = f"{title}\n{company}\n{job_record.get('description') or ''}"

    canvas = _PdfCanvas()

    name = str(profile.get("name") or src_env.get("CANDIDATE_NAME") or "Candidate CV").strip()
    canvas.draw_wrapped(name, font_size=16.0, leading=19.0, bold=True, gray=0.05)
    if title or company:
        target_line = f"Target Role: {title}" + (f" - {company}" if company else "")
        canvas.draw_wrapped(target_line, font_size=10.0, leading=13.5, bold=True, gray=0.25)

    links = profile.get("links") or {}
    display_loc = str(
        profile.get("display_location")
        or src_env.get("CANDIDATE_DISPLAY_LOCATION")
        or profile.get("location")
        or src_env.get("CANDIDATE_LOCATION")
        or ""
    ).strip()
    contact_parts = [
        display_loc,
        str(profile.get("email") or src_env.get("CANDIDATE_EMAIL") or "").strip(),
        str(profile.get("phone") or src_env.get("CANDIDATE_PHONE") or "").strip(),
        str(links.get("github") or "").strip(),
        str(links.get("portfolio") or "").strip(),
        str(links.get("linkedin") or "").strip(),
    ]
    contact_line = " | ".join(p for p in contact_parts if p)
    if contact_line:
        canvas.draw_wrapped(contact_line, font_size=8.8, leading=12.0, bold=False, gray=0.30)

    summary = str(profile.get("candidate_summary") or "").strip()
    if summary:
        canvas.section_header("Summary")
        canvas.draw_wrapped(summary, font_size=9.5, leading=13.0)

    draft = job_record.get("draft") or {}
    raw_bullets = draft.get("bullets") or []
    bullet_texts = [
        _clean_claim_id_leaks(str(b.get("text", b) if isinstance(b, dict) else b))
        for b in raw_bullets
    ]
    bullet_texts = [b for b in bullet_texts if b]
    if not bullet_texts:
        bullet_texts = [b.text for b in fallback_grounded_bullets(job_record, profile, limit=4)]
    if bullet_texts:
        canvas.section_header("Role-Tailored Highlights")
        for bullet in bullet_texts[:5]:
            canvas.draw_bullet(bullet)

    ranked_skills = rank_skills_for_job([str(s) for s in (profile.get("skills") or [])], job_text)
    if ranked_skills:
        canvas.section_header("Technical Skills")
        canvas.draw_wrapped(", ".join(ranked_skills), font_size=9.3, leading=12.8)

    def _draw_experience_and_projects() -> None:
        experience = profile.get("experience") or []
        if experience:
            canvas.section_header("Experience")
            for exp in experience:
                role = str(exp.get("role") or "").strip()
                exp_co = str(exp.get("company") or "").strip()
                period = str(exp.get("period") or "").strip()
                header = " - ".join(p for p in (role, exp_co) if p)
                if period:
                    header = f"{header} ({period})" if header else period
                if header:
                    canvas.draw_wrapped(header, font_size=9.8, leading=13.5, bold=True, gray=0.08)
                highlights = _rank_items_by_overlap(
                    list(exp.get("highlights") or []),
                    lambda h: str(h),
                    job_text,
                )
                for h in highlights:
                    h_text = _clean_claim_id_leaks(str(h))
                    if h_text:
                        canvas.draw_bullet(h_text)
                canvas.y -= 3.0

        projects = _rank_items_by_overlap(
            list(profile.get("projects") or []),
            lambda p: f"{p.get('name', '')} {p.get('summary', '')}",
            job_text,
        )
        if projects:
            canvas.section_header("Selected Projects")
            for proj in projects:
                p_name = str(proj.get("name") or "").strip()
                p_sum = _clean_claim_id_leaks(str(proj.get("summary") or "").strip())
                line = f"{p_name}: {p_sum}" if (p_name and p_sum) else (p_name or p_sum)
                if line:
                    canvas.draw_bullet(line)

    def _draw_education() -> None:
        education = profile.get("education") or []
        if education:
            canvas.section_header("Education")
            for edu in education:
                deg = str(edu.get("degree") or "").strip()
                inst = str(edu.get("institution") or "").strip()
                status = str(edu.get("status") or "").strip()
                main = " - ".join(p for p in (deg, inst) if p)
                if status:
                    main = f"{main} ({status})" if main else status
                if main:
                    canvas.draw_bullet(main)

    education_first = job_record.get("route") in (ROUTE_PATH_B, ROUTE_PATH_C) or bool(
        _GRAD_OR_FELLOW_RE.search(title)
    )
    if education_first:
        _draw_education()
        _draw_experience_and_projects()
    else:
        _draw_experience_and_projects()
        _draw_education()

    return canvas.to_bytes()


def generate_jobs_list_pdf(
    rows: list[dict[str, Any]],
    *,
    title: str = "Job Radar - Jobs List",
    subtitle: str = "",
) -> bytes:
    """Render a multi-page ATS-clean PDF list of jobs with route, fit, status, and apply URLs."""
    canvas = _PdfCanvas()
    canvas.draw_wrapped(title, font_size=14.5, leading=18.0, bold=True, gray=0.05)
    if subtitle:
        canvas.draw_wrapped(subtitle, font_size=9.0, leading=12.5, bold=False, gray=0.30)
    canvas.section_header(f"Jobs ({len(rows)})")

    if not rows:
        canvas.draw_wrapped("No matching jobs found.", font_size=9.5, leading=13.0)
        return canvas.to_bytes()

    for r in rows:
        jid = r.get("job_id")
        role = str(r.get("title") or "").strip()
        company = str(r.get("company") or "").strip()
        canvas.ensure_space(38.0)
        canvas.draw_wrapped(
            f"#{jid} - {role} @ {company}", font_size=9.5, leading=13.0, bold=True, gray=0.08
        )

        meta_parts = [str(r.get("route") or "Unscored")]
        if r.get("fit_score") is not None:
            meta_parts.append(f"fit {r['fit_score']}/100")
        if r.get("auth_tag"):
            meta_parts.append(str(r["auth_tag"]))
        if r.get("app_status"):
            meta_parts.append(f"status: {r['app_status']}")
        if r.get("outreach_status"):
            meta_parts.append(f"outreach: {r['outreach_status']}")
        date_str = str(
            r.get("outreach_sent_at") or r.get("app_updated_at") or r.get("created_at") or ""
        )[:10]
        if date_str:
            meta_parts.append(date_str)
        canvas.draw_wrapped(" | ".join(meta_parts), font_size=8.5, leading=11.5, bold=False, gray=0.25)

        url = str(r.get("url") or "").strip()
        if url:
            canvas.draw_wrapped(url, font_size=8.2, leading=11.0, bold=False, gray=0.30)
        canvas.y -= 4.0

    return canvas.to_bytes()
