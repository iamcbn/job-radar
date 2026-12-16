from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from services.job_agent.agents.comp_router import ROUTE_PATH_B, ROUTE_PATH_C
from services.job_agent.agents.tailor_agent import (
    _EMBEDDING_JD_RE,
    _JUNK_PROJECT_RE,
    _OFF_DOMAIN_BIO_RE,
    _OFF_DOMAIN_CLINICAL_RE,
    _OFF_DOMAIN_PROTEIN_RE,
    _OFF_DOMAIN_SKILL_RE,
    _clean_claim_id_leaks,
    _is_bio_jd,
    _is_local_domestic_job,
    fallback_cover_letter,
    fallback_grounded_bullets,
    is_bio_jd_text,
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
    if ch in "ilI.,;:'!|/":
        factor = 0.30
    elif ch in "fjrt()[]- ":
        factor = 0.37
    elif ch in "mwMW@#%&":
        factor = 0.78
    elif ch.isupper():
        factor = 0.66
    else:
        factor = 0.555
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


def format_first_and_surname(raw_name: str) -> str:
    """Format a candidate name as 'First Surname', handling 'SURNAME, FIRST MIDDLE' and middle names."""
    clean = " ".join(_normalize_ascii(raw_name).split()).strip()
    if not clean:
        return ""

    def _norm_tok(tok: str) -> str:
        return tok.title() if (tok.isupper() or tok.islower()) else tok

    if "," in clean:
        surname_part, given_part = [p.strip() for p in clean.split(",", 1)]
        s_words = [w for w in re.split(r"\s+", surname_part) if w]
        g_words = [w for w in re.split(r"\s+", given_part) if w]
        if g_words and s_words:
            return f"{_norm_tok(g_words[0])} {_norm_tok(s_words[0])}"

    words = [w for w in re.split(r"\s+", clean) if w]
    if len(words) >= 2:
        return f"{_norm_tok(words[0])} {_norm_tok(words[-1])}"
    return _norm_tok(words[0])


def build_tailored_cv_filename(
    company: str,
    title: str,
    job_id: int | None = None,
    candidate_name: str = "",
) -> str:
    """Build a clean ASCII PDF filename with candidate name, role, and company."""
    display_name = format_first_and_surname(candidate_name)
    name_part = re.sub(r"[^A-Za-z0-9]+", "_", display_name).strip("_")
    role_part = re.sub(r"[^A-Za-z0-9]+", "_", _normalize_ascii(title)).strip("_") or "Role"
    co_part = re.sub(r"[^A-Za-z0-9]+", "_", _normalize_ascii(company)).strip("_") or "Company"
    if name_part and display_name.lower() != "candidate cv":
        stem = f"{name_part[:28]}_{role_part[:40]}_{co_part[:24]}".strip("_")
        return f"{stem[:96]}.pdf"
    stem = f"CV_{co_part[:24]}_{role_part[:42]}".strip("_")
    if not stem or stem == "CV":
        stem = f"CV_Job_{job_id or 'Draft'}"
    return f"{stem[:76]}.pdf"


def build_cover_letter_filename(
    company: str,
    title: str,
    job_id: int | None = None,
    candidate_name: str = "",
) -> str:
    """Build a clean ASCII PDF filename for a tailored cover letter."""
    display_name = format_first_and_surname(candidate_name)
    name_part = re.sub(r"[^A-Za-z0-9]+", "_", display_name).strip("_")
    role_part = re.sub(r"[^A-Za-z0-9]+", "_", _normalize_ascii(title)).strip("_") or "Role"
    co_part = re.sub(r"[^A-Za-z0-9]+", "_", _normalize_ascii(company)).strip("_") or "Company"
    if name_part and display_name.lower() != "candidate cv":
        stem = f"{name_part[:24]}_Cover_Letter_{role_part[:32]}_{co_part[:22]}".strip("_")
        return f"{stem[:96]}.pdf"
    stem = f"Cover_Letter_{co_part[:24]}_{role_part[:36]}".strip("_")
    if not stem or stem == "Cover_Letter":
        stem = f"Cover_Letter_Job_{job_id or 'Draft'}"
    return f"{stem[:76]}.pdf"


_GENERIC_SKILL_WORDS = frozenset(
    {
        "data", "tools", "patterns", "systems", "analytics", "learning", "knowledge",
        "science", "engineering", "models", "model", "based", "analysis", "managed",
        "basic", "advanced",
    }
)
_BI_JD_RE = re.compile(
    r"\b(?:dashboards?|analytical\s+reports?|business\s+intelligence|kpis?|reporting|power\s*bi|tableau|looker)\b",
    re.IGNORECASE,
)
_BI_TOOL_RE = re.compile(r"\b(?:power\s*bi|tableau|looker|excel)\b", re.IGNORECASE)
_GENERIC_TECH_TERMS = frozenset({"python", "git", "git & github", "github", "jupyter notebook", "html", "css", "excel"})


def _is_skill_match(skill: str, haystack: str, tokens: set[str]) -> bool:
    parts = [p.strip().lower() for p in re.split(r"[/,()]+", skill) if p.strip()]
    if any((part in haystack if len(part) >= 3 else part in tokens) for part in parts):
        return True
    for part in parts:
        if " " in part:
            for word in re.findall(r"[a-z0-9+#.-]+", part):
                if len(word) >= 4 and word not in _GENERIC_SKILL_WORDS:
                    if re.search(rf"\b{re.escape(word)}\b", haystack):
                        return True
    if skill.strip().lower() in {"power bi", "tableau", "looker", "excel"} and _BI_JD_RE.search(haystack):
        return True
    return False


def _skill_match_count(skills: list[str], job_text: str) -> int:
    haystack = (job_text or "").lower()
    tokens = set(re.findall(r"[a-z0-9+#.-]+", haystack))
    return sum(1 for raw in skills if str(raw).strip() and _is_skill_match(str(raw).strip(), haystack, tokens))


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
        if _is_skill_match(skill, haystack, tokens):
            matched.append(skill)
        else:
            other.append(skill)
    return matched + other


_RANK_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "into", "that", "this", "are", "was", "were",
        "have", "has", "had", "will", "can", "all", "our", "you", "your", "their", "they",
        "them", "its", "not", "but", "about", "across", "using", "used", "via", "over",
        "under", "more", "most", "such", "also", "been", "being", "both", "each", "other",
        "some", "than", "then", "there", "these", "those", "very", "when", "where", "which",
        "while", "who", "work", "working", "role", "team", "company", "experience", "strong",
        "skills", "ability", "data", "insights", "actionable", "operational", "decision",
        "making", "improvement", "customer", "satisfaction", "project", "projects", "system",
        "systems", "building", "built", "developed", "designed", "progress",
    }
)
_SHORT_TECH_TOKENS = frozenset({"ai", "ml", "bi", "dl", "cv", "go", "r", "c++", "c#"})


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9+#.-]+", (text or "").lower())
        if (len(tok) >= 3 or tok in _SHORT_TECH_TOKENS) and tok not in _RANK_STOPWORDS
    }


def _term_in_text(term: str, haystack: str, tokens: set[str]) -> bool:
    clean = term.strip().lower()
    if not clean:
        return False
    return (clean in haystack) if len(clean) >= 3 else (clean in tokens)


def _rank_items_by_overlap(
    items: list[Any],
    text_fn: Callable[[Any], str],
    job_text: str,
) -> list[Any]:
    job_tokens = _content_tokens(job_text)
    scored: list[tuple[int, int, Any]] = []
    for idx, item in enumerate(items):
        item_tokens = _content_tokens(text_fn(item))
        scored.append((-len(job_tokens & item_tokens), idx, item))
    scored.sort(key=lambda x: (x[0], x[1]))
    return [item for _, _, item in scored]


def rank_projects_for_job(
    projects: list[dict[str, Any]],
    job_text: str,
    *,
    profile_skills: list[str] | None = None,
    draft_bullets: list[str] | None = None,
    is_bio_jd: bool | None = None,
) -> list[dict[str, Any]]:
    """Rank projects by weighted tech-stack/skill hits, domain alignment, and draft bullets."""
    haystack = (job_text or "").lower()
    bio_jd = is_bio_jd_text(job_text) if is_bio_jd is None else is_bio_jd
    allow_embed = bool(_EMBEDDING_JD_RE.search(haystack))
    allow_clinical = bio_jd or bool(re.search(r"\b(?:streamlit|shap|health|clinical|medical)\b", haystack))
    bi_jd = bool(_BI_JD_RE.search(haystack))

    job_tokens_all = set(re.findall(r"[a-z0-9+#.-]+", haystack))
    job_content = _content_tokens(job_text)
    skill_terms = [
        part.strip().lower()
        for raw_skill in (profile_skills or [])
        for part in re.split(r"[,/|;()]+", str(raw_skill))
        if part.strip()
    ]
    bullets = [str(b).strip() for b in (draft_bullets or []) if str(b).strip()]

    scored: list[tuple[float, int, dict[str, Any]]] = []
    for idx, proj in enumerate(projects):
        name = str(proj.get("name") or "")
        stack = str(proj.get("stack") or "")
        summary = str(proj.get("summary") or "")
        highlights = " ".join(str(h) for h in (proj.get("highlights") or []))
        proj_prose = f"{name} {summary} {highlights}".strip()
        proj_blob = f"{proj_prose} {stack}".lower()
        proj_blob_tokens = set(re.findall(r"[a-z0-9+#.-]+", proj_blob))
        proj_content = _content_tokens(f"{proj_prose} {stack}")

        tech_terms = {
            part.strip().lower()
            for part in re.split(r"[,/|;()]+", stack)
            if part.strip()
        }
        for sk in skill_terms:
            if _term_in_text(sk, proj_blob, proj_blob_tokens):
                tech_terms.add(sk)

        matched_tech = [t for t in tech_terms if _term_in_text(t, haystack, job_tokens_all)]
        tech_hits = len(matched_tech)
        specialized_hits = sum(1 for t in matched_tech if t not in _GENERIC_TECH_TERMS)
        overlap_score = len(job_content & proj_content) / (max(len(proj_content), 4) ** 0.5)
        bullet_boost = 2.5 if any(_token_overlap_ratio(b, proj_prose) >= 0.40 for b in bullets) else 0.0
        bi_boost = 3.0 if (bi_jd and _BI_TOOL_RE.search(f"{stack} {proj_prose}")) else 0.0

        penalty = 0.0
        if _JUNK_PROJECT_RE.search(f"{name} {summary}"):
            penalty += 6.0
        if not bio_jd and specialized_hits == 0:
            if not allow_embed and _OFF_DOMAIN_PROTEIN_RE.search(proj_blob):
                penalty += 6.0
            elif _OFF_DOMAIN_BIO_RE.search(proj_blob):
                penalty += 5.0
            if not allow_clinical and _OFF_DOMAIN_CLINICAL_RE.search(proj_blob):
                penalty += 2.5

        total_score = tech_hits * 3.0 + overlap_score + bullet_boost + bi_boost - penalty
        scored.append((-total_score, idx, proj))

    scored.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in scored]


def select_projects_for_cv(
    projects: list[dict[str, Any]],
    job_text: str,
    *,
    profile_skills: list[str] | None = None,
    draft_bullets: list[str] | None = None,
    is_bio_jd: bool | None = None,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Rank projects and drop junk/off-domain repos when sufficient relevant projects exist."""
    bio_jd = is_bio_jd_text(job_text) if is_bio_jd is None else is_bio_jd
    ranked = rank_projects_for_job(
        projects,
        job_text,
        profile_skills=profile_skills,
        draft_bullets=draft_bullets,
        is_bio_jd=bio_jd,
    )
    allow_embed = bool(_EMBEDDING_JD_RE.search((job_text or "").lower()))
    filtered: list[dict[str, Any]] = []
    for proj in ranked:
        blob = f"{proj.get('name', '')} {proj.get('summary', '')} {proj.get('stack', '')} {' '.join(proj.get('highlights') or [])}"
        if _JUNK_PROJECT_RE.search(blob):
            continue
        if not bio_jd and not allow_embed and _OFF_DOMAIN_PROTEIN_RE.search(blob):
            continue
        filtered.append(proj)
    chosen = filtered if len(filtered) >= 2 else (filtered or ranked)
    return chosen[:limit]


class _PdfCanvas:
    def __init__(self) -> None:
        self.pages: list[list[str]] = [[]]
        self.page_annots: list[list[tuple[float, float, float, float, str]]] = [[]]
        self.y = _PAGE_HEIGHT - _MARGIN_TOP

    def _ops(self) -> list[str]:
        return self.pages[-1]

    def ensure_space(self, needed: float) -> None:
        if self.y - needed < _MARGIN_BOTTOM:
            self.pages.append([])
            self.page_annots.append([])
            self.y = _PAGE_HEIGHT - _MARGIN_TOP

    def gap(self, pts: float) -> None:
        self.y -= pts

    def draw_rule(self) -> None:
        self.y -= 4.0
        self.ensure_space(16.0)
        line_y = self.y
        self._ops().append(
            f"0.72 G 0.6 w {_MARGIN_X:.2f} {line_y:.2f} m {_PAGE_WIDTH - _MARGIN_X:.2f} {line_y:.2f} l S 0 G"
        )
        self.y -= 16.0

    def draw_text(
        self,
        text: str,
        x: float,
        font_size: float,
        bold: bool = False,
        italic: bool = False,
        gray: float = 0.08,
        rgb: tuple[float, float, float] | None = None,
    ) -> None:
        font_ref = "/F2" if bold else ("/F3" if italic else "/F1")
        escaped = _pdf_escape(text)
        color_op = (
            f"{rgb[0]:.2f} {rgb[1]:.2f} {rgb[2]:.2f} rg"
            if rgb is not None
            else f"{gray:.2f} g"
        )
        self._ops().append(
            f"BT {font_ref} {font_size:.1f} Tf {color_op} 1 0 0 1 {x:.2f} {self.y:.2f} Tm ({escaped}) Tj ET"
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
        italic: bool = False,
        gray: float = 0.12,
    ) -> None:
        for line in _wrap_text(text, max_width, font_size, bold=bold):
            self.ensure_space(leading)
            self.draw_text(line, x, font_size, bold=bold, italic=italic, gray=gray)
            self.y -= leading

    def draw_left_right(
        self,
        left_text: str,
        right_text: str = "",
        *,
        font_size: float = 9.8,
        leading: float = 13.5,
        bold: bool = True,
        right_bold: bool = False,
        gray: float = 0.08,
    ) -> None:
        right_norm = " ".join(_normalize_ascii(right_text).split())
        if not right_norm:
            self.draw_wrapped(left_text, font_size=font_size, leading=leading, bold=bold, gray=gray)
            return
        right_w = _text_width(right_norm, font_size, bold=right_bold)
        left_max_w = max(120.0, _CONTENT_WIDTH - right_w - 14.0)
        left_lines = _wrap_text(left_text, left_max_w, font_size, bold=bold) or [""]
        for idx, line in enumerate(left_lines):
            self.ensure_space(leading)
            if line:
                self.draw_text(line, _MARGIN_X, font_size, bold=bold, gray=gray)
            if idx == 0:
                right_x = max(_MARGIN_X + 10.0, _PAGE_WIDTH - _MARGIN_X - right_w)
                self.draw_text(right_norm, right_x, font_size, bold=right_bold, gray=0.28)
            self.y -= leading

    def draw_labeled_line(
        self,
        label: str,
        body: str,
        *,
        font_size: float = 9.2,
        leading: float = 12.6,
        gray: float = 0.12,
    ) -> None:
        clean_label = " ".join(_normalize_ascii(label).split())
        clean_body = " ".join(_normalize_ascii(body).split())
        if not clean_body:
            return
        if not clean_label:
            self.draw_wrapped(clean_body, font_size=font_size, leading=leading, gray=gray)
            return

        label_w = _text_width(clean_label, font_size, bold=True)
        first_max_w = _CONTENT_WIDTH - label_w - 4.0
        if first_max_w < 90.0:
            self.draw_wrapped(clean_label, font_size=font_size, leading=leading, bold=True, gray=0.08)
            self.draw_wrapped(clean_body, font_size=font_size, leading=leading, gray=gray)
            return

        words = clean_body.split(" ")
        first_line_words: list[str] = []
        idx = 0
        while idx < len(words):
            cand = " ".join([*first_line_words, words[idx]])
            if _text_width(cand, font_size, bold=False) <= first_max_w:
                first_line_words.append(words[idx])
                idx += 1
            else:
                break

        self.ensure_space(leading)
        self.draw_text(clean_label, _MARGIN_X, font_size, bold=True, gray=0.08)
        if first_line_words:
            self.draw_text(
                " ".join(first_line_words),
                _MARGIN_X + label_w + 4.0,
                font_size,
                bold=False,
                gray=gray,
            )
        self.y -= leading

        remaining = " ".join(words[idx:]).strip()
        if remaining:
            self.draw_wrapped(remaining, font_size=font_size, leading=leading, gray=gray)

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

    def draw_inline_links(
        self,
        items: list[tuple[str, str | None]],
        *,
        label: str = "",
        font_size: float = 8.8,
        leading: float = 12.0,
        gray: float = 0.24,
    ) -> None:
        clean_items: list[tuple[str, str | None]] = []
        for raw_txt, raw_uri in items:
            txt = " ".join(_normalize_ascii(str(raw_txt or "")).split())
            if not txt:
                continue
            uri = str(raw_uri or "").strip() or None
            clean_items.append((txt, uri))
        if not clean_items:
            return
        clean_label = " ".join(_normalize_ascii(label).split())
        self.ensure_space(leading)
        label_w = _text_width(clean_label, font_size, bold=True) if clean_label else 0.0
        if clean_label:
            self.draw_text(clean_label, _MARGIN_X, font_size, bold=True, gray=0.08)
        indent_x = _MARGIN_X + label_w + 4.0 if (clean_label and _CONTENT_WIDTH - label_w >= 120.0) else _MARGIN_X
        cursor_x = indent_x
        on_same_line = False
        if clean_label and indent_x == _MARGIN_X:
            self.y -= leading
            self.ensure_space(leading)

        for disp, uri in clean_items:
            disp_w = _text_width(disp, font_size, bold=False)
            sep = " | " if on_same_line else ""
            sep_w = _text_width(sep, font_size, bold=False) if sep else 0.0
            if on_same_line and cursor_x + sep_w + disp_w > _PAGE_WIDTH - _MARGIN_X:
                self.y -= leading
                self.ensure_space(leading)
                cursor_x = indent_x
                sep = ""
                sep_w = 0.0
            if sep:
                self.draw_text(sep, cursor_x, font_size, bold=False, gray=gray)
                cursor_x += sep_w
            is_clickable = bool(uri and uri.lower().startswith(("http://", "https://", "mailto:")))
            self.draw_text(
                disp,
                cursor_x,
                font_size,
                bold=False,
                gray=gray,
                rgb=(0.08, 0.24, 0.52) if is_clickable else None,
            )
            if is_clickable and uri is not None:
                self.page_annots[-1].append(
                    (cursor_x, self.y - 2.0, cursor_x + disp_w, self.y + font_size, uri)
                )
            cursor_x += disp_w + 2.5
            on_same_line = True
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

    def to_bytes(self, *, title: str = "", author: str = "") -> bytes:
        page_count = len(self.pages)
        # Objects: 1=Catalog, 2=Pages, 3=Helvetica, 4=Helvetica-Bold, 5=Helvetica-Oblique, 6=Info, then (Page, Content) pairs
        objects: list[bytes] = [b""] * (6 + page_count * 2)
        kid_refs = " ".join(f"{7 + i * 2} 0 R" for i in range(page_count))
        objects[0] = b"<< /Type /Catalog /Pages 2 0 R >>"
        objects[1] = f"<< /Type /Pages /Kids [{kid_refs}] /Count {page_count} >>".encode("ascii")
        objects[2] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"
        objects[3] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"
        objects[4] = b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>"

        creator = author or "job-radar"
        info_parts: list[str] = [f"/Creator ({_pdf_escape(creator)})"]
        if title:
            info_parts.append(f"/Title ({_pdf_escape(title)})")
        if author:
            info_parts.append(f"/Author ({_pdf_escape(author)})")
        objects[5] = f"<< {' '.join(info_parts)} >>".encode("latin-1", errors="replace")

        for i, ops in enumerate(self.pages):
            page_obj_idx = 6 + i * 2
            content_obj_idx = page_obj_idx + 1
            annot_refs: list[str] = []
            for x1, y1, x2, y2, url in self.page_annots[i]:
                annot_obj_id = len(objects) + 1
                objects.append(
                    (
                        f"<< /Type /Annot /Subtype /Link /Rect [{x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f}] "
                        f"/Border [0 0 0] /A << /S /URI /URI ({_pdf_escape(url)}) >> >>"
                    ).encode("latin-1", errors="replace")
                )
                annot_refs.append(f"{annot_obj_id} 0 R")
            annots_part = f" /Annots [{' '.join(annot_refs)}]" if annot_refs else ""
            stream_bytes = "\n".join(ops).encode("latin-1", errors="replace")
            objects[page_obj_idx] = (
                f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {int(_PAGE_WIDTH)} {int(_PAGE_HEIGHT)}] "
                f"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >>"
                f"{annots_part} /Contents {content_obj_idx + 1} 0 R >>"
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
                f"trailer\n<< /Size {len(offsets)} /Root 1 0 R /Info 6 0 R >>\n"
                f"startxref\n{xref_pos}\n%%EOF\n"
            ).encode("ascii")
        )
        return bytes(out)


def _format_display_link(url: str) -> str:
    clean = re.sub(r"^https?://(?:www\.)?", "", (url or "").strip(), flags=re.IGNORECASE)
    return clean.rstrip("/")


def _build_contact_items(
    display_loc: str,
    profile: Mapping[str, Any],
    src_env: Mapping[str, str],
) -> list[tuple[str, str | None]]:
    items: list[tuple[str, str | None]] = []
    if display_loc:
        items.append((display_loc, None))
    email = str(profile.get("email") or src_env.get("CANDIDATE_EMAIL") or "").strip()
    if email:
        items.append((email, f"mailto:{email}"))
    links = profile.get("links") or {}
    for key in ("linkedin", "github", "portfolio"):
        raw_u = str(links.get(key) or "").strip()
        if not raw_u:
            continue
        uri = raw_u if raw_u.lower().startswith(("http://", "https://")) else f"https://{raw_u}"
        items.append((_format_display_link(uri) or uri, uri))
    return items


def _token_overlap_ratio(a: str, b: str) -> float:
    ta = {t for t in re.findall(r"[a-z0-9+#.-]+", (a or "").lower()) if len(t) >= 3}
    tb = {t for t in re.findall(r"[a-z0-9+#.-]+", (b or "").lower()) if len(t) >= 3}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / min(len(ta), len(tb))


def _tailor_highlights_inplace(
    highlights: list[str],
    draft_bullets: list[str],
    job_text: str,
) -> list[str]:
    """Prioritize role/project highlights by JD relevance and promote matching draft bullets in place."""
    ranked = [
        _clean_claim_id_leaks(str(h))
        for h in _rank_items_by_overlap(list(highlights), lambda x: str(x), job_text)
        if _clean_claim_id_leaks(str(h))
    ]
    if not ranked or not draft_bullets:
        return ranked

    promoted: list[str] = []
    remaining = list(ranked)
    for db in draft_bullets:
        best_idx = -1
        best_score = 0.0
        for idx, h in enumerate(remaining):
            score = _token_overlap_ratio(db, h)
            if score > best_score:
                best_score = score
                best_idx = idx
        if best_idx >= 0 and best_score >= 0.45:
            remaining.pop(best_idx)
            if db not in promoted:
                promoted.append(db)
    return promoted + remaining


def _resolve_header_location(
    job_record: Mapping[str, Any],
    profile: Mapping[str, Any],
    src_env: Mapping[str, str],
) -> str:
    """Resolve CV/cover-letter header location: real city on domestic roles, display_location on remote roles."""
    display_loc = str(
        profile.get("display_location")
        or src_env.get("CANDIDATE_DISPLAY_LOCATION")
        or profile.get("location")
        or src_env.get("CANDIDATE_LOCATION")
        or ""
    ).strip()
    if _is_local_domestic_job(job_record, profile):
        local_loc = str(profile.get("local_location") or "").strip()
        if local_loc:
            return local_loc
        if (
            display_loc
            and "utc+" not in display_loc.lower()
            and "gmt+" not in display_loc.lower()
            and "overlap" not in display_loc.lower()
        ):
            return display_loc
        return ""
    return display_loc


def generate_tailored_cv_pdf(
    job_record: dict[str, Any],
    profile: dict[str, Any],
    env: Mapping[str, str] | None = None,
    *,
    canvas: Any | None = None,
) -> bytes:
    """Render an ATS-friendly single-column tailored CV PDF from verified profile data + job draft."""
    from services.job_agent.agents.tailor_agent import fallback_tailored_summary

    src_env = env if env is not None else os.environ
    title = str(job_record.get("title") or "").strip()
    company = str(job_record.get("company") or "").strip()
    job_text = f"{title}\n{company}\n{job_record.get('description') or ''}"
    is_bio = _is_bio_jd(job_record)

    canvas = canvas if canvas is not None else _PdfCanvas()

    raw_name = str(profile.get("name") or src_env.get("CANDIDATE_NAME") or "").strip()
    display_name = format_first_and_surname(raw_name) or "Candidate CV"
    pdf_title = " - ".join(p for p in (display_name, title, company) if p)

    canvas.draw_wrapped(display_name, font_size=15.5, leading=18.5, bold=True, gray=0.05)
    if title or company:
        target_line = " - ".join(p for p in (title, company) if p)
        canvas.draw_wrapped(target_line, font_size=10.0, leading=13.5, bold=True, gray=0.22)

    display_loc = _resolve_header_location(job_record, profile, src_env)
    canvas.draw_inline_links(
        _build_contact_items(display_loc, profile, src_env),
        font_size=8.6,
        leading=11.8,
        gray=0.30,
    )

    draft = job_record.get("draft") or {}
    summary = _clean_claim_id_leaks(str(draft.get("tailored_summary") or "").strip())
    if not summary:
        cand_sum = _clean_claim_id_leaks(str(profile.get("candidate_summary") or "").strip())
        if cand_sum and (is_bio or not _OFF_DOMAIN_BIO_RE.search(cand_sum)):
            summary = cand_sum
        elif cand_sum or profile.get("experience") or profile.get("skills"):
            summary = fallback_tailored_summary(job_record, profile)
    if summary:
        canvas.section_header("Professional Summary")
        canvas.draw_wrapped(summary, font_size=9.5, leading=13.0)

    raw_bullets = draft.get("bullets") or []
    draft_bullets = [
        _clean_claim_id_leaks(str(b.get("text", b) if isinstance(b, dict) else b))
        for b in raw_bullets
    ]
    draft_bullets = [b for b in draft_bullets if b]

    experience = profile.get("experience") or []
    projects_raw = profile.get("projects") or []
    if not experience and not projects_raw:
        if not draft_bullets:
            draft_bullets = [b.text for b in fallback_grounded_bullets(job_record, profile, limit=4)]
        if draft_bullets:
            canvas.section_header("Role-Tailored Highlights")
            for bullet in draft_bullets[:5]:
                canvas.draw_bullet(bullet)

    skill_groups = profile.get("skill_groups") or {}
    if isinstance(skill_groups, dict) and skill_groups:
        canvas.section_header("Skills")
        scored_groups: list[tuple[int, int, str, list[str]]] = []
        for idx, (group_name, group_items) in enumerate(skill_groups.items()):
            items = [str(s).strip() for s in (group_items or []) if str(s).strip()]
            if not is_bio:
                items = [
                    s for s in items
                    if not _OFF_DOMAIN_BIO_RE.search(s) and not _OFF_DOMAIN_SKILL_RE.search(s)
                ]
            if not items:
                continue
            ranked_group = rank_skills_for_job(items, job_text)
            hits = _skill_match_count(items, job_text)
            scored_groups.append((-hits, idx, str(group_name).strip(), ranked_group))
        scored_groups.sort(key=lambda x: (x[0], x[1]))
        for _, _, group_name, ranked_group in scored_groups:
            canvas.draw_labeled_line(f"{group_name}:", ", ".join(ranked_group))
    else:
        raw_flat_skills = [str(s).strip() for s in (profile.get("skills") or []) if str(s).strip()]
        if not is_bio:
            raw_flat_skills = [
                s for s in raw_flat_skills
                if not _OFF_DOMAIN_BIO_RE.search(s) and not _OFF_DOMAIN_SKILL_RE.search(s)
            ] or raw_flat_skills
        ranked_skills = rank_skills_for_job(raw_flat_skills, job_text)
        if ranked_skills:
            canvas.section_header("Technical Skills")
            canvas.draw_wrapped(", ".join(ranked_skills), font_size=9.3, leading=12.8)

    def _draw_experience_and_projects() -> None:
        if experience:
            canvas.section_header("Work Experience")
            for exp in experience:
                role = str(exp.get("role") or "").strip()
                exp_co = str(exp.get("company") or "").strip()
                period = str(exp.get("period") or "").strip()
                scope = _clean_claim_id_leaks(str(exp.get("scope") or "").strip())
                header = " | ".join(p for p in (exp_co, role) if p)
                if header or period:
                    canvas.draw_left_right(header or period, period if header else "")
                if scope:
                    canvas.draw_wrapped(scope, font_size=9.1, leading=12.2, italic=True, gray=0.24)
                highlights = _tailor_highlights_inplace(
                    list(exp.get("highlights") or []),
                    draft_bullets,
                    job_text,
                )
                for h_text in highlights[:5]:
                    canvas.draw_bullet(h_text)
                canvas.gap(3.5)

        projects = select_projects_for_cv(
            list(projects_raw),
            job_text,
            profile_skills=list(profile.get("skills") or []),
            draft_bullets=draft_bullets,
            is_bio_jd=is_bio,
            limit=3,
        )
        if projects:
            canvas.section_header("Projects")
            for proj in projects:
                canvas.ensure_space(68.0)
                p_name = str(proj.get("name") or "").strip()
                p_stack = str(proj.get("stack") or "").strip()
                p_links: list[str] = []
                for raw_u in [*(proj.get("links") or []), proj.get("url"), proj.get("github"), proj.get("demo")]:
                    u = str(raw_u or "").strip()
                    if u.lower().startswith(("http://", "https://")) and u not in p_links:
                        p_links.append(u)
                p_highlights = list(proj.get("highlights") or [])
                p_sum = _clean_claim_id_leaks(str(proj.get("summary") or "").strip())
                if not p_highlights and p_sum:
                    p_highlights = [p_sum]
                tailored_p_highlights = _tailor_highlights_inplace(p_highlights, draft_bullets, job_text)
                if p_name:
                    canvas.draw_wrapped(p_name, font_size=9.8, leading=13.2, bold=True, gray=0.08)
                if p_stack:
                    canvas.draw_labeled_line("Stack:", p_stack, font_size=9.0, leading=12.2, gray=0.22)
                if p_links:
                    canvas.draw_inline_links(
                        [(_format_display_link(u) or u, u) for u in p_links[:2]],
                        label="Links:",
                        font_size=8.8,
                        leading=11.8,
                        gray=0.24,
                    )
                for ph in tailored_p_highlights:
                    canvas.draw_bullet(ph)
                canvas.gap(2.5)

    def _draw_leadership() -> None:
        leadership = profile.get("leadership") or []
        if leadership:
            canvas.section_header("Community & Leadership")
            for item in leadership:
                l_role = str(item.get("role") or "").strip()
                l_org = str(item.get("organization") or "").strip()
                l_period = str(item.get("period") or "").strip()
                header = " - ".join(p for p in (l_role, l_org) if p)
                if header or l_period:
                    canvas.draw_left_right(header or l_period, l_period if header else "")
                for h in item.get("highlights") or []:
                    h_text = _clean_claim_id_leaks(str(h))
                    if h_text:
                        canvas.draw_bullet(h_text)
                canvas.gap(2.5)

    def _draw_education() -> None:
        education = profile.get("education") or []
        if education:
            canvas.section_header("Education")
            for edu in education:
                deg = str(edu.get("degree") or "").strip()
                inst = str(edu.get("institution") or "").strip()
                status = str(edu.get("status") or "").strip()
                details = str(edu.get("details") or "").strip()
                main = " | ".join(p for p in (inst, deg) if p)
                if main:
                    canvas.draw_wrapped(main, font_size=9.6, leading=13.0, bold=True, gray=0.08)
                sub_parts = [p for p in (details, status) if p]
                if len(sub_parts) == 2 and sub_parts[0].lower() == sub_parts[1].lower():
                    sub_parts = [sub_parts[0]]
                if sub_parts:
                    canvas.draw_wrapped(" | ".join(sub_parts), font_size=9.1, leading=12.2, gray=0.22)
                canvas.gap(2.0)

    def _draw_certifications() -> None:
        certs = profile.get("certifications") or []
        if certs:
            canvas.section_header("Achievements and Certifications")
            for cert in certs:
                c_text = _clean_claim_id_leaks(str(cert))
                if c_text:
                    canvas.draw_bullet(c_text)

    education_first = job_record.get("route") in (ROUTE_PATH_B, ROUTE_PATH_C) or bool(
        _GRAD_OR_FELLOW_RE.search(title)
    )
    if education_first:
        _draw_education()
        _draw_experience_and_projects()
        _draw_leadership()
        _draw_certifications()
    else:
        _draw_experience_and_projects()
        _draw_leadership()
        _draw_education()
        _draw_certifications()

    return canvas.to_bytes(title=pdf_title, author=display_name)


def generate_cover_letter_pdf(
    job_record: dict[str, Any],
    profile: dict[str, Any],
    cover_letter: dict[str, Any] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    now: datetime | None = None,
    canvas: Any | None = None,
) -> bytes:
    """Render an ATS-clean tailored Cover Letter PDF grounded in verified profile data and JD."""
    src_env = env if env is not None else os.environ
    title = str(job_record.get("title") or "").strip()
    company = str(job_record.get("company") or "").strip()

    raw_name = str(profile.get("name") or src_env.get("CANDIDATE_NAME") or "").strip()
    display_name = format_first_and_surname(raw_name) or "Candidate"
    pdf_title = " - ".join(p for p in (display_name, "Cover Letter", title, company) if p)

    canvas = canvas if canvas is not None else _PdfCanvas()
    canvas.draw_wrapped(display_name, font_size=15.5, leading=18.5, bold=True, gray=0.05)
    subtitle_parts = ["Cover Letter", title, company]
    subtitle = " - ".join(p for p in subtitle_parts if p)
    if subtitle:
        canvas.draw_wrapped(subtitle, font_size=10.0, leading=13.5, bold=True, gray=0.22)

    display_loc = _resolve_header_location(job_record, profile, src_env)
    canvas.draw_inline_links(
        _build_contact_items(display_loc, profile, src_env),
        font_size=8.6,
        leading=11.8,
        gray=0.30,
    )

    canvas.draw_rule()

    ref_now = now or datetime.now(timezone.utc)
    canvas.draw_wrapped(ref_now.strftime("%B %d, %Y"), font_size=9.5, leading=13.0, gray=0.25)
    canvas.gap(4.0)

    subject_role = " - ".join(p for p in (title, company) if p)
    if subject_role:
        canvas.draw_wrapped(
            f"Re: Application for {subject_role}",
            font_size=10.0,
            leading=14.0,
            bold=True,
            gray=0.08,
        )
        canvas.gap(6.0)

    letter = cover_letter if cover_letter else fallback_cover_letter(job_record, profile)
    greeting = str(letter.get("greeting") or "Dear Hiring Team,").strip()
    paragraphs = [str(p).strip() for p in (letter.get("paragraphs") or []) if str(p).strip()]
    closing = str(letter.get("closing") or "Sincerely,").strip()

    canvas.draw_wrapped(greeting, font_size=9.8, leading=13.8, gray=0.10)
    canvas.gap(6.0)

    for para in paragraphs:
        canvas.draw_wrapped(para, font_size=9.8, leading=13.8, gray=0.12)
        canvas.gap(7.0)

    canvas.gap(4.0)
    canvas.draw_wrapped(closing, font_size=9.8, leading=13.8, gray=0.10)
    canvas.gap(4.0)
    canvas.draw_wrapped(display_name, font_size=10.0, leading=13.8, bold=True, gray=0.05)

    return canvas.to_bytes(title=pdf_title, author=display_name)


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
