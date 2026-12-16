from __future__ import annotations

import io
import re
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
from xml.sax.saxutils import escape as _sax_escape

from pypdf import PdfReader

from services.job_agent.cv_pdf import (
    build_cover_letter_filename,
    build_tailored_cv_filename,
    generate_cover_letter_pdf,
    generate_tailored_cv_pdf,
)

DOCX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

_XML_FORBIDDEN_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_BULLET_LINE_RE = re.compile(r"^\s*(?:[•\u2022\u25aa\u25cf\-\*])\s+(.+)$")
_CONTENT_WIDTH_TWIPS = 10368

_CONTENT_TYPES_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
    '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
    "</Types>"
)
_ROOT_RELS_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
    "</Relationships>"
)
_STYLES_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
    "<w:docDefaults><w:rPrDefault><w:rPr>"
    '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>'
    '<w:sz w:val="20"/><w:szCs w:val="20"/><w:color w:val="1F2937"/>'
    "</w:rPr></w:rPrDefault></w:docDefaults>"
    '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
    '<w:name w:val="Normal"/><w:qFormat/></w:style></w:styles>'
)


def _xml_escape(text: str) -> str:
    return _sax_escape(_XML_FORBIDDEN_RE.sub("", text or ""), {'"': "&quot;", "'": "&apos;"})


class _DocxCanvas:
    """Drop-in OOXML canvas matching _PdfCanvas's rendering interface."""

    def __init__(self) -> None:
        self._paragraphs: list[str] = []
        self._hyperlinks: list[tuple[str, str]] = []

    @staticmethod
    def _run(
        text: str,
        *,
        font_size: float = 10.0,
        bold: bool = False,
        italic: bool = False,
        color: str = "1F2937",
        underline: bool = False,
    ) -> str:
        hp = max(12, int(round(font_size * 2)))
        props = [
            '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:cs="Calibri"/>',
            f'<w:sz w:val="{hp}"/><w:szCs w:val="{hp}"/><w:color w:val="{color}"/>',
        ]
        if bold:
            props.append("<w:b/>")
        if italic:
            props.append("<w:i/>")
        if underline:
            props.append('<w:u w:val="single"/>')
        return f'<w:r><w:rPr>{"".join(props)}</w:rPr><w:t xml:space="preserve">{_xml_escape(text)}</w:t></w:r>'

    def ensure_space(self, needed: float) -> None:
        return None

    def gap(self, pts: float) -> None:
        return None

    def draw_wrapped(
        self,
        text: str,
        *,
        font_size: float = 9.5,
        bold: bool = False,
        italic: bool = False,
        gray: float = 0.12,
        **_: Any,
    ) -> None:
        clean = " ".join((text or "").split())
        if not clean:
            return
        color = "111827" if (bold and gray <= 0.12) else ("4B5563" if gray >= 0.22 else "1F2937")
        p_pr = '<w:pPr><w:spacing w:before="0" w:after="80" w:line="252" w:lineRule="auto"/></w:pPr>'
        self._paragraphs.append(f"<w:p>{p_pr}{self._run(clean, font_size=font_size, bold=bold, italic=italic, color=color)}</w:p>")

    def draw_left_right(
        self,
        left_text: str,
        right_text: str = "",
        *,
        font_size: float = 9.8,
        bold: bool = True,
        right_bold: bool = False,
        **_: Any,
    ) -> None:
        left_clean = " ".join((left_text or "").split())
        right_clean = " ".join((right_text or "").split())
        if not right_clean:
            self.draw_wrapped(left_clean, font_size=font_size, bold=bold, gray=0.08)
            return
        p_pr = (
            f'<w:pPr><w:tabs><w:tab w:val="right" w:pos="{_CONTENT_WIDTH_TWIPS}"/></w:tabs>'
            '<w:spacing w:before="60" w:after="30" w:line="240" w:lineRule="auto"/></w:pPr>'
        )
        runs = [
            self._run(left_clean, font_size=font_size, bold=bold, color="111827"),
            "<w:r><w:tab/></w:r>",
            self._run(right_clean, font_size=font_size, bold=right_bold, color="4B5563"),
        ]
        self._paragraphs.append(f'<w:p>{p_pr}{"".join(runs)}</w:p>')

    def draw_labeled_line(self, label: str, body: str, *, font_size: float = 9.2, **_: Any) -> None:
        clean_label = " ".join((label or "").split())
        clean_body = " ".join((body or "").split())
        if not clean_body:
            return
        if not clean_label:
            self.draw_wrapped(clean_body, font_size=font_size)
            return
        p_pr = '<w:pPr><w:spacing w:before="20" w:after="50" w:line="245" w:lineRule="auto"/></w:pPr>'
        runs = [
            self._run(f"{clean_label} ", font_size=font_size, bold=True, color="111827"),
            self._run(clean_body, font_size=font_size, color="1F2937"),
        ]
        self._paragraphs.append(f'<w:p>{p_pr}{"".join(runs)}</w:p>')

    def draw_bullet(self, text: str, *, font_size: float = 9.5, **_: Any) -> None:
        clean = " ".join((text or "").split())
        if not clean:
            return
        p_pr = '<w:pPr><w:ind w:left="360" w:hanging="180"/><w:spacing w:before="10" w:after="45" w:line="245" w:lineRule="auto"/></w:pPr>'
        runs = [self._run("• ", font_size=font_size, bold=True, color="374151"), self._run(clean, font_size=font_size)]
        self._paragraphs.append(f'<w:p>{p_pr}{"".join(runs)}</w:p>')

    def draw_inline_links(
        self,
        items: list[tuple[str, str | None]],
        *,
        label: str = "",
        font_size: float = 8.8,
        **_: Any,
    ) -> None:
        clean_items = [(" ".join(str(t or "").split()), str(u or "").strip() or None) for t, u in items if str(t or "").strip()]
        if not clean_items:
            return
        parts: list[str] = []
        clean_label = " ".join((label or "").split())
        if clean_label:
            parts.append(self._run(f"{clean_label} ", font_size=font_size, bold=True, color="111827"))
        for idx, (disp, uri) in enumerate(clean_items):
            if idx > 0:
                parts.append(self._run(" | ", font_size=font_size, color="6B7280"))
            if uri and uri.lower().startswith(("http://", "https://", "mailto:")):
                rel_id = f"rId{len(self._hyperlinks) + 2}"
                self._hyperlinks.append((rel_id, uri))
                parts.append(f'<w:hyperlink r:id="{rel_id}" w:history="1">{self._run(disp, font_size=font_size, color="143D85", underline=True)}</w:hyperlink>')
            else:
                parts.append(self._run(disp, font_size=font_size, color="4B5563"))
        self._paragraphs.append(f'<w:p><w:pPr><w:spacing w:before="20" w:after="60" w:line="240" w:lineRule="auto"/></w:pPr>{"".join(parts)}</w:p>')

    def section_header(self, title: str) -> None:
        clean = " ".join((title or "").split()).upper()
        if not clean:
            return
        p_pr = (
            '<w:pPr><w:keepNext/>'
            '<w:pBdr><w:bottom w:val="single" w:sz="6" w:space="2" w:color="9CA3AF"/></w:pBdr>'
            '<w:spacing w:before="160" w:after="70" w:line="240" w:lineRule="auto"/></w:pPr>'
        )
        self._paragraphs.append(f'<w:p>{p_pr}{self._run(clean, font_size=10.5, bold=True, color="111827")}</w:p>')

    def draw_rule(self) -> None:
        self._paragraphs.append(
            '<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="9CA3AF"/></w:pBdr>'
            '<w:spacing w:before="60" w:after="100"/></w:pPr></w:p>'
        )

    def add_page_break(self) -> None:
        self._paragraphs.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    def to_bytes(self, **_: Any) -> bytes:
        document_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<w:body>{"".join(self._paragraphs)}'
            '<w:sectPr><w:pgSz w:w="12240" w:h="15840"/>'
            '<w:pgMar w:top="936" w:right="936" w:bottom="936" w:left="936" w:header="720" w:footer="720" w:gutter="0"/>'
            "</w:sectPr></w:body></w:document>"
        )
        rels = ['<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>']
        for rel_id, target_url in self._hyperlinks:
            rels.append(f'<Relationship Id="{rel_id}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink" Target="{_xml_escape(target_url)}" TargetMode="External"/>')
        doc_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f'{"".join(rels)}</Relationships>'
        )
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", _CONTENT_TYPES_XML.encode("utf-8"))
            zf.writestr("_rels/.rels", _ROOT_RELS_XML.encode("utf-8"))
            zf.writestr("word/_rels/document.xml.rels", doc_rels_xml.encode("utf-8"))
            zf.writestr("word/styles.xml", _STYLES_XML.encode("utf-8"))
            zf.writestr("word/document.xml", document_xml.encode("utf-8"))
        return buf.getvalue()


def build_tailored_cv_docx_filename(
    company: str,
    title: str,
    job_id: int | None = None,
    candidate_name: str = "",
) -> str:
    return re.sub(r"\.pdf$", ".docx", build_tailored_cv_filename(company, title, job_id, candidate_name=candidate_name), flags=re.I)


def build_cover_letter_docx_filename(
    company: str,
    title: str,
    job_id: int | None = None,
    candidate_name: str = "",
) -> str:
    return re.sub(r"\.pdf$", ".docx", build_cover_letter_filename(company, title, job_id, candidate_name=candidate_name), flags=re.I)


def build_converted_docx_filename(pdf_filename: str) -> str:
    stem = Path((pdf_filename or "").strip()).stem
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._-") or "converted_document"
    return f"{safe_stem[:80]}.docx"


def generate_tailored_cv_docx(
    job_record: dict[str, Any],
    profile: dict[str, Any],
    env: Mapping[str, str] | None = None,
) -> bytes:
    """Render an ATS-friendly tailored CV .docx using the shared CV layout."""
    return generate_tailored_cv_pdf(job_record, profile, env=env, canvas=_DocxCanvas())


def generate_cover_letter_docx(
    job_record: dict[str, Any],
    profile: dict[str, Any],
    cover_letter: dict[str, Any] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> bytes:
    """Render an ATS-clean tailored Cover Letter .docx using the shared cover-letter layout."""
    return generate_cover_letter_pdf(job_record, profile, cover_letter, env=env, now=now, canvas=_DocxCanvas())


def _append_structured_text(canvas: _DocxCanvas, text: str) -> None:
    para_lines: list[str] = []

    def _flush() -> None:
        if para_lines:
            canvas.draw_wrapped(" ".join(para_lines), font_size=10.0)
            para_lines.clear()

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            _flush()
            continue
        md = _MD_HEADING_RE.match(line)
        if md:
            _flush()
            heading = md.group(2).strip()
            if len(md.group(1)) == 1:
                canvas.draw_wrapped(heading, font_size=14.0, bold=True, gray=0.05)
            else:
                canvas.section_header(heading)
            continue
        bullet = _BULLET_LINE_RE.match(raw_line)
        if bullet:
            _flush()
            canvas.draw_bullet(bullet.group(1).strip(), font_size=9.8)
            continue
        letters = [ch for ch in line if ch.isalpha()]
        if 3 <= len(line) <= 56 and len(letters) >= 3 and line.isupper() and not line.endswith((".", ",", ";")):
            _flush()
            canvas.section_header(line)
            continue
        para_lines.append(line)
    _flush()


def render_text_to_docx(text: str) -> bytes:
    """Render plain or lightweight-markdown text into a clean .docx document."""
    canvas = _DocxCanvas()
    _append_structured_text(canvas, text)
    return canvas.to_bytes()


# shortcut: pypdf text extraction drops complex multi-column/table layouts; upgrade to pdf2docx if layout fidelity is needed.
def convert_pdf_bytes_to_docx(pdf_bytes: bytes) -> tuple[bytes, dict[str, Any]]:
    """Convert text-based PDF bytes into .docx bytes on CPU using pypdf + pure-Python OOXML."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    page_texts = [(page.extract_text() or "").strip() for page in reader.pages]
    non_empty = [p for p in page_texts if p]
    if not non_empty:
        raise ValueError("PDF appears to be empty or image-only (scanned PDFs require OCR).")

    links: list[str] = []
    seen: set[str] = set()
    for page in reader.pages:
        for annot in page.get("/Annots") or []:
            try:
                uri = str(((annot.get_object().get("/A") or {}).get("/URI")) or "").strip()
            except Exception:
                uri = ""
            if uri and uri not in seen:
                seen.add(uri)
                links.append(uri)

    canvas = _DocxCanvas()
    for idx, page_text in enumerate(non_empty):
        if idx > 0:
            canvas.add_page_break()
        _append_structured_text(canvas, page_text)
    if links:
        canvas.section_header("Extracted Links")
        for uri in links[:20]:
            canvas.draw_inline_links([(uri, uri)], font_size=9.0)

    full_text = "\n\n".join(non_empty)
    return canvas.to_bytes(), {
        "page_count": len(reader.pages),
        "char_count": len(full_text),
        "extracted_text": full_text,
        "links": links,
    }
