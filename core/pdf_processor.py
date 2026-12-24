"""PDF text extraction, Unicode/math normalization, table parsing, universal metadata extraction, and OCR fallback."""

from __future__ import annotations

import io
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import pymupdf as fitz
from PIL import Image

from config import get_config
from core.ocr_processor import OCRProcessor
from database.models import PageText

_AFFILIATION_KEYWORDS = (
    "university",
    "institute",
    "department",
    "dept.",
    "faculty",
    "school of",
    "college",
    "laboratory",
    "laboratories",
    "research center",
    "centre for",
    "academy",
    "hospital",
    "google",
    "microsoft",
    "meta ai",
    "openai",
    "deepmind",
    "amazon",
    "nvidia",
    "ibm",
    "adobe",
    "correspondence",
    "equal contribution",
    "preprint",
    "under review",
    "published as",
    "proceedings",
    "conference",
    "workshop",
    "journal",
    "copyright",
    "arxiv:",
    "doi:",
    "http://",
    "https://",
    "keywords",
    "index terms",
    "draft of",
    "chapter ",
    "edition",
    "volume ",
    "language processing",
    "natural language",
    "speech and",
    "machine learning",
    "deep learning",
    "artificial intelligence",
    "computer science",
    "information retrieval",
    "january",
    "february",
    "march",
    "april",
    "may ",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)

_NON_PERSON_SINGLE_WORDS = {
    "draft", "chapter", "section", "edition", "volume", "figure", "table",
    "abstract", "introduction", "conclusion", "appendix", "speech", "language",
    "processing", "retrieval", "learning", "neural", "network", "networks",
    "system", "systems", "model", "models", "framework", "analysis", "survey",
    "review", "overview", "tutorial", "method", "methods", "approach", "data",
    "science", "engineering", "algorithm", "algorithms", "report", "technical",
    "mr", "mrs", "ms", "miss", "sir", "lord", "example", "user", "reader",
}

_GENERIC_AUTHOR_VALUES = {
    "unknown",
    "user",
    "admin",
    "administrator",
    "author",
    "authors",
    "anonymous",
    "none",
    "microsoft word",
    "latex",
    "tex",
    "adobe",
}

_MATH_SHORT_LINE_RE = re.compile(
    r"^[A-Za-z0-9=+\-*/^_<>≤≥≠≈∈∉∑∏∫√∞αβγδεθλμσφψωΔΣΠΩ()\[\]{}.,:;]{1,4}$"
)

# Duplicated Greek letters and mathematical symbols produced by faux-bold/layered PDF rendering
_DUP_MATH_SYMBOL_RE = re.compile(
    r"([αβγδεζηθικλμνξπρστυφχψωΓΔΘΛΞΠΣΦΨΩ∑∏∫√∞±×÷≈≠≤≥∈∉⊂⊃⊆⊇∪∩∀∃∇∂→←↔⇒⇔])\s*\1+"
)

# Duplicated math operators (excluding '==' and '--' used in code/markdown)
_DUP_OPERATOR_RE = re.compile(r"([±×÷≈≠≤≥∈∉∑∏∫√∇∂])\1+")


@dataclass
class ExtractedDocument:
    file_path: str
    page_count: int
    pages: list[PageText] = field(default_factory=list)
    ocr_pages_count: int = 0
    title: str = ""
    authors: str = ""
    publication_year: str = ""
    abstract: str = ""
    warnings: list[str] = field(default_factory=list)


class PDFProcessor:
    """Extracts page-indexed text, normalized math/tables, universal metadata, and OCR from research PDFs."""

    def __init__(
        self,
        min_chars_per_page: Optional[int] = None,
        ocr_dpi: Optional[int] = None,
        ocr_processor: Optional[OCRProcessor] = None,
        llm_service: Optional[Any] = None,
    ) -> None:
        cfg = get_config()
        self.min_chars_per_page = (
            min_chars_per_page if min_chars_per_page is not None else cfg.min_chars_per_page_for_text
        )
        self.ocr_dpi = ocr_dpi if ocr_dpi is not None else cfg.ocr_dpi
        self.ocr = ocr_processor or OCRProcessor()
        self.llm_service = llm_service

    @staticmethod
    def validate_pdf_bytes(file_bytes: bytes, max_mb: int = 50) -> tuple[bool, str]:
        if not file_bytes:
            return False, "Uploaded file is empty."
        size_mb = len(file_bytes) / (1024 * 1024)
        if size_mb > max_mb:
            return False, f"File exceeds maximum allowed size ({max_mb} MB)."
        if not file_bytes[:10].lstrip().startswith(b"%PDF-"):
            return False, "File does not appear to be a valid PDF document."
        try:
            with fitz.open(stream=file_bytes, filetype="pdf") as doc:
                if doc.page_count == 0:
                    return False, "PDF has zero pages."
                if doc.needs_pass:
                    return False, "PDF is password-protected and cannot be processed."
        except Exception as exc:
            return False, f"Corrupted or unreadable PDF: {exc}"
        return True, ""

    @staticmethod
    def _collapse_math_ascii_echoes(text: str) -> str:
        """
        Collapse dual-layer PDF overlays where a Mathematical Alphanumeric Symbol run
        (U+1D400-U+1D7FF, e.g. '𝑡𝑓' or '𝑥') is immediately echoed by its NFKC ASCII/Greek
        counterpart (e.g. '𝑡𝑓 t f' -> 'tf', '𝛼 α' -> 'α').
        """
        pattern = re.compile(r"([\U0001D400-\U0001D7FF]+)")
        out: list[str] = []
        pos = 0
        for m in pattern.finditer(text):
            start, end = m.span()
            if start < pos:
                continue
            out.append(text[pos:start])
            math_run = m.group(1)
            nfkc_val = unicodedata.normalize("NFKC", math_run)
            out.append(nfkc_val)
            # Check if text immediately after math_run echoes nfkc_val (optionally spaced per char)
            chars_re = r"\s*".join(re.escape(ch) for ch in nfkc_val if not ch.isspace())
            if chars_re:
                echo_m = re.match(r"\s+" + chars_re + r"(?![A-Za-z0-9])", text[end:])
                if echo_m:
                    pos = end + echo_m.end()
                    continue
            pos = end
        out.append(text[pos:])
        return "".join(out)

    @classmethod
    def normalize_unicode_and_math(cls, text: str) -> str:
        """
        Apply universal NFKC Unicode normalization and deduplicate faux-bold / layered
        mathematical symbols, ASCII echoes, subscripts, ligatures, and zero-width characters.
        """
        if not text:
            return ""
        # Collapse dual-layer U+1D400-U+1D7FF + ASCII echo overlays before NFKC
        norm = cls._collapse_math_ascii_echoes(text)
        # NFKC normalizes ligatures (ﬁ->fi, ﬂ->fl), math alphanumerics, compat glyphs, and fullwidth forms
        norm = unicodedata.normalize("NFKC", norm)
        # Remove invisible zero-width chars and soft hyphens
        norm = re.sub(r"[\u200b\u200c\u200d\ufeff\u00ad]", "", norm)
        # Normalize non-breaking spaces
        norm = norm.replace("\u00a0", " ")
        # Deduplicate repeated math symbols / Greek letters caused by overlaid PDF drawing passes
        norm = _DUP_MATH_SYMBOL_RE.sub(r"\1", norm)
        norm = _DUP_OPERATOR_RE.sub(r"\1", norm)
        # Deduplicate repeated subscript/superscript tokens like "_i _i" or "^2 ^2"
        norm = re.sub(r"([_^](?:\{[A-Za-z0-9]+\}|[A-Za-z0-9]))(?:\s*\1)+", r"\1", norm)
        # Deduplicate short 2-5 char math word followed by spaced-out single-char echo (e.g., "tf t f" -> "tf")
        norm = re.sub(
            r"\b([a-z]{2,5})\s+(?:[a-z]\s+){1,4}[a-z]\b",
            lambda m: m.group(1)
            if "".join(m.group(0).split()[1:]) == m.group(1)
            else m.group(0),
            norm,
        )
        # Collapse consecutive identical single-letter math variable echoes (e.g., "k k" -> "k", "x x" -> "x")
        norm = re.sub(r"\b([a-zA-HJ-Z])\s+\1\b", r"\1", norm)
        # Clean stray space before commas (e.g., "t , d" -> "t, d")
        norm = re.sub(r"\s+,", ",", norm)
        # Collapse excessive horizontal whitespace (preserving newlines)
        norm = re.sub(r"[ \t]{2,}", " ", norm)
        return norm

    @classmethod
    def postprocess_extracted_text(cls, text: str) -> str:
        """
        Normalize extracted block text so Unicode/math glyphs, hyphenated words, and
        orphaned subscript/superscript/math lines rejoin cleanly while preserving paragraphs and tables.
        """
        if not text:
            return ""
        cleaned = cls.normalize_unicode_and_math(text)
        # Rejoin soft-hyphenated words across line breaks (e.g., "retriev-\nal" -> "retrieval")
        cleaned = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", cleaned)
        # Rejoin orphaned subscript/superscript line breaks (e.g., "x\n_i" -> "x_i", "c\n^2" -> "c^2")
        cleaned = re.sub(r"([A-Za-z0-9)\]}])\s*\n\s*([_^][A-Za-z0-9{])", r"\1\2", cleaned)

        lines = cleaned.splitlines()
        out_lines: list[str] = []
        math_buf: list[str] = []

        def _flush_math() -> None:
            if not math_buf:
                return
            if len(math_buf) >= 2:
                joined = " ".join(math_buf)
                joined = re.sub(r"\s+([,.;:)\]}])", r"\1", joined)
                joined = re.sub(r"([(\[{])\s+", r"\1", joined)
                joined = re.sub(r"\s+([_^])", r"\1", joined)
                out_lines.append(joined)
            else:
                out_lines.extend(math_buf)
            math_buf.clear()

        for raw_ln in lines:
            stripped = raw_ln.strip()
            if stripped.startswith("|") and stripped.endswith("|"):
                _flush_math()
                out_lines.append(stripped)
                continue

            if not stripped:
                _flush_math()
                if out_lines and out_lines[-1] != "":
                    out_lines.append("")
                continue

            if len(stripped) <= 4 and _MATH_SHORT_LINE_RE.match(stripped) and not stripped.endswith(":"):
                math_buf.append(stripped)
            else:
                _flush_math()
                out_lines.append(stripped)

        _flush_math()
        result = "\n".join(out_lines)
        return re.sub(r"\n{3,}", "\n\n", result).strip()

    @classmethod
    def _format_table_as_markdown(cls, rows: list[list[Any]]) -> str:
        if not rows:
            return ""
        cleaned_rows: list[list[str]] = []
        max_cols = max((len(r) for r in rows if r), default=0)
        if max_cols < 2:
            return ""
        for r in rows:
            cells = [
                cls.normalize_unicode_and_math(re.sub(r"\s+", " ", str(c or ""))).strip().replace("|", "\\|")
                for c in r
            ]
            while len(cells) < max_cols:
                cells.append("")
            if any(cells):
                cleaned_rows.append(cells[:max_cols])
        if len(cleaned_rows) < 2:
            return ""
        header = "| " + " | ".join(cleaned_rows[0]) + " |"
        sep = "| " + " | ".join("---" for _ in range(max_cols)) + " |"
        body = ["| " + " | ".join(row) + " |" for row in cleaned_rows[1:]]
        return "\n".join([header, sep] + body)

    def _extract_page_block_aware(self, page: fitz.Page) -> str:
        """
        Extract text from a PDF page using table detection + block-aware layout ordering
        to keep tables intact and avoid character fragmentation in equations.
        """
        table_entries: list[tuple[float, fitz.Rect, str]] = []
        try:
            finder = page.find_tables()
            tables = getattr(finder, "tables", None) or []
            for tbl in tables:
                bbox = fitz.Rect(tbl.bbox)
                md = self._format_table_as_markdown(tbl.extract() or [])
                if md:
                    table_entries.append((bbox.y0, bbox, md))
        except Exception:
            table_entries = []

        items: list[tuple[float, float, str]] = []
        for y0, _, md in table_entries:
            items.append((y0, 0.0, md))

        try:
            blocks = page.get_text("blocks", sort=True) or []
        except Exception:
            blocks = []

        if not blocks:
            return self.postprocess_extracted_text((page.get_text("text") or "").strip())

        for blk in blocks:
            if len(blk) < 7 or blk[6] != 0:
                continue
            bx0, by0, bx1, by1, btext = (
                float(blk[0]),
                float(blk[1]),
                float(blk[2]),
                float(blk[3]),
                str(blk[4] or ""),
            )
            if not btext.strip():
                continue
            blk_rect = fitz.Rect(bx0, by0, bx1, by1)
            inside_table = False
            for _, t_rect, _ in table_entries:
                inter = blk_rect & t_rect
                if not inter.is_empty and blk_rect.get_area() > 0:
                    if (inter.get_area() / blk_rect.get_area()) >= 0.5:
                        inside_table = True
                        break
            if inside_table:
                continue

            norm_block = self.postprocess_extracted_text(btext)
            if norm_block:
                items.append((by0, bx0, norm_block))

        items.sort(key=lambda item: (round(item[0], 1), round(item[1], 1)))
        return re.sub(r"\n{3,}", "\n\n", "\n\n".join(txt for _, _, txt in items)).strip()

    @staticmethod
    def _extract_year(raw_date: str, first_page_text: str) -> str:
        if first_page_text:
            arxiv_m = re.search(r"\barxiv\s*:\s*(\d{2})(?:0[1-9]|1[0-2])\.\d{4,5}", first_page_text, flags=re.I)
            if arxiv_m:
                yy = int(arxiv_m.group(1))
                return f"{2000 + yy}" if yy <= 35 else f"{1900 + yy}"

            pub_m = re.search(
                r"(?:©|\(c\)|copyright|published|proceedings|iclr|neurips|icml|acl|emnlp|cvpr|aaai|ieee|acm|springer|elsevier)\D{0,25}\b(19[89]\d|20[0-3]\d)\b",
                first_page_text[:2500],
                flags=re.IGNORECASE,
            )
            if pub_m:
                return pub_m.group(1)

        if raw_date:
            m = re.search(r"(19\d{2}|20\d{2})", raw_date)
            if m:
                return m.group(1)

        if first_page_text:
            top_text = first_page_text[:1500]
            m = re.search(r"\b(19[89]\d|20[0-3]\d)\b", top_text)
            if m:
                return m.group(1)
        return ""

    @staticmethod
    def _extract_abstract(first_two_pages_text: str) -> str:
        if not first_two_pages_text:
            return ""
        m = re.search(
            r"(?is)\babstract\b[\s:\-\n]+(.+?)(?=\n\s*(?:1\.?\s*introduction|keywords|index terms|ccs concepts|i\.\s*introduction)\b)",
            first_two_pages_text,
        )
        if m:
            abstract = re.sub(r"\s+", " ", m.group(1)).strip()
            return abstract[:2000]
        return ""

    @staticmethod
    def _infer_title_from_dict(first_page: Optional[fitz.Page]) -> str:
        if first_page is None:
            return ""
        try:
            page_dict = first_page.get_text("dict") or {}
        except Exception:
            return ""

        page_height = float(first_page.rect.height or 800.0)
        spans_info: list[tuple[float, float, str]] = []
        for blk in page_dict.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for ln in blk.get("lines", []):
                y0 = float((ln.get("bbox") or [0, 0, 0, 0])[1])
                if y0 > page_height * 0.55:
                    continue
                line_text_parts: list[str] = []
                max_size = 0.0
                for sp in ln.get("spans", []):
                    txt = str(sp.get("text") or "").strip()
                    if not txt:
                        continue
                    size = float(sp.get("size") or 0.0)
                    max_size = max(max_size, size)
                    line_text_parts.append(txt)
                line_text = " ".join(line_text_parts).strip()
                if not line_text or len(line_text) < 4:
                    continue
                low = line_text.lower()
                if re.match(
                    r"^(arxiv:|preprint|proceedings|ieee|acm|doi:|http|published as|draft of|copyright|©)",
                    low,
                ):
                    continue
                if "@" in line_text or low in {"abstract", "introduction"}:
                    continue
                spans_info.append((max_size, y0, line_text))

        if not spans_info:
            return ""

        top_font = max(s[0] for s in spans_info)
        if top_font < 11.5:
            return ""
        title_lines = [txt for sz, _, txt in sorted(spans_info, key=lambda x: x[1]) if sz >= top_font * 0.9]
        if not title_lines:
            return ""
        candidate = " ".join(title_lines[:3]).strip()
        return candidate[:220] if "@" not in candidate else ""

    @staticmethod
    def _infer_title_from_first_page(first_page_text: str) -> str:
        if not first_page_text:
            return ""
        lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]
        candidates: list[str] = []
        for ln in lines[:10]:
            if re.match(
                r"^(arxiv:|preprint|proceedings|ieee|acm|doi:|http|published as|draft of|copyright|©)",
                ln.lower(),
            ):
                continue
            if len(ln) >= 10:
                candidates.append(ln)
            if len(candidates) >= 2:
                break
        if not candidates:
            return ""
        joined = candidates[0]
        if (
            len(candidates) > 1
            and len(joined) < 60
            and "@" not in candidates[1]
            and len(candidates[1]) < 90
            and candidates[1][:1].isupper()
        ):
            joined = f"{joined} {candidates[1]}"
        return joined[:220] if "@" not in joined else ""

    @staticmethod
    def _is_plausible_person_name(name: str) -> bool:
        cleaned = re.sub(r"\s+", " ", (name or "")).strip(" .-")
        if not cleaned or "@" in cleaned or any(ch.isdigit() for ch in cleaned):
            return False
        words = cleaned.split()
        if not (2 <= len(words) <= 5):
            return False
        low = cleaned.lower()
        if low in _GENERIC_AUTHOR_VALUES or any(kw in low for kw in _AFFILIATION_KEYWORDS):
            return False
        # Reject honorific narrative examples (e.g., "Mr. Babbage") or topic/header words
        norm_words = [w.strip(".,:;()").lower() for w in words]
        if any(nw in _NON_PERSON_SINGLE_WORDS for nw in norm_words):
            return False
        # Require at least two capitalized tokens (ignoring short particles like 'de', 'van', 'von')
        cap_words = [w for w in words if re.match(r"^[A-Z][A-Za-z'\-\.]*$", w)]
        return len(cap_words) >= 2

    @classmethod
    def _clean_author_candidate(cls, raw: str) -> list[str]:
        cleaned = re.sub(r"[*†‡§¶∗]+", "", raw)
        cleaned = re.sub(r"(?<=[A-Za-z\.])\s*[\d,]+\b", "", cleaned)
        cleaned = re.sub(r"\([^)]*\)", "", cleaned)
        parts = re.split(r"\s*(?:,|;|\band\b|&)\s*", cleaned)
        authors: list[str] = []
        for part in parts:
            name = re.sub(r"\s+", " ", part).strip(" .-")
            if cls._is_plausible_person_name(name):
                authors.append(name)
        return authors

    @classmethod
    def _sanitize_author_list(cls, raw_authors: Any) -> str:
        if isinstance(raw_authors, list):
            items = [str(x).strip() for x in raw_authors if str(x).strip()]
        elif isinstance(raw_authors, str):
            items = [x.strip() for x in re.split(r"\s*(?:,|;|\band\b)\s*", raw_authors) if x.strip()]
        else:
            return ""

        clean_names: list[str] = []
        for item in items:
            cleaned = re.sub(r"[*†‡§¶∗]+", "", item)
            cleaned = re.sub(r"(?<=[A-Za-z\.])\s*\d+\b", "", cleaned)
            cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-")
            if cls._is_plausible_person_name(cleaned) and cleaned not in clean_names:
                clean_names.append(cleaned)
        return ", ".join(clean_names[:15])

    @classmethod
    def _infer_authors_from_first_page(cls, first_page_text: str, title: str = "") -> str:
        if not first_page_text:
            return ""
        lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]
        header_lines: list[str] = []
        for ln in lines[:25]:
            low = ln.lower()
            if re.match(r"^(?:\d+\.?\s*)?(?:abstract|introduction|keywords|index terms)\b", low):
                break
            # Stop once body prose sentences begin (so in-text example names are never parsed)
            if ln.endswith(".") and len(ln.split()) >= 7:
                break
            header_lines.append(ln)

        norm_title = re.sub(r"\s+", " ", title.lower()).strip()
        filtered: list[str] = []
        for ln in header_lines:
            low = ln.lower()
            if norm_title and (low in norm_title or norm_title in low):
                continue
            if "@" in ln or any(kw in low for kw in _AFFILIATION_KEYWORDS):
                continue
            filtered.append(ln)

        found_authors: list[str] = []
        for ln in filtered[:8]:
            for auth in cls._clean_author_candidate(ln):
                if auth not in found_authors:
                    found_authors.append(auth)

        return ", ".join(found_authors[:15])

    def _llm_extract_universal_metadata(self, front_pages_text: str) -> tuple[str, str, str]:
        """
        Universal LLM metadata extractor over pages 1-2 for any document type
        (arXiv, IEEE, ACM, Springer, Elsevier, textbooks, or technical reports).
        Returns (title, authors_csv, year) or empty strings on missing/unavailable.
        """
        if not self.llm_service or not self.llm_service.is_configured():
            return "", "", ""
        if not front_pages_text.strip():
            return "", "", ""

        prompt = (
            "Extract bibliographic metadata from the opening pages (pages 1-2) of this academic document.\n"
            "This may be an arXiv preprint, IEEE/ACM/Springer/Elsevier paper, textbook chapter, or technical report.\n"
            "STRICT RULES:\n"
            "1. title: The main paper, chapter, or report title (ignore running headers, book series names like 'Language Processing', or draft banners).\n"
            "2. authors: JSON array of GENUINE HUMAN author names ONLY. Strictly exclude universities, departments, "
            "affiliations, emails, running headers, draft timestamps (e.g., 'Draft of August...'), and fictional or historical in-text example names (e.g., 'Mr. Babbage').\n"
            "3. year: 4-digit publication, copyright, or draft year (ignore years cited inside body text).\n"
            "4. If any field cannot be reliably determined from the opening pages, return \"\" (or [] for authors). Never invent data.\n\n"
            "Return ONLY valid JSON matching this schema:\n"
            '{"title": "", "authors": [], "year": ""}\n\n'
            f"OPENING PAGES TEXT:\n{front_pages_text[:4500]}"
        )
        resp = self.llm_service.generate(
            prompt=prompt,
            system_prompt=(
                "Extract clean bibliographic metadata strictly from the provided opening pages. "
                "Return valid JSON only and never fabricate missing fields."
            ),
            temperature=0.0,
            max_tokens=350,
        )
        if not resp.success or not resp.text:
            return "", "", ""

        raw = resp.text.strip()
        fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL)
        raw_json = fence.group(1) if fence else raw
        m = re.search(r"(\{.*\})", raw_json, flags=re.DOTALL)
        if not m:
            return "", "", ""
        try:
            data = json.loads(m.group(1))
        except Exception:
            return "", "", ""

        llm_title = self.normalize_unicode_and_math(str(data.get("title") or "").strip())[:220]
        llm_authors = self._sanitize_author_list(data.get("authors"))
        yr_raw = str(data.get("year") or data.get("publication_year") or "").strip()
        yr_m = re.search(r"\b(19\d{2}|20\d{2})\b", yr_raw)
        llm_year = yr_m.group(1) if yr_m else ""
        return llm_title, llm_authors, llm_year

    def extract(self, pdf_path: Path | str, force_ocr: bool = False) -> ExtractedDocument:
        path = Path(pdf_path)
        if not path.exists():
            raise FileNotFoundError(f"PDF file not found: {path}")

        pages: list[PageText] = []
        ocr_pages_count = 0
        warnings: list[str] = []

        with fitz.open(str(path)) as doc:
            page_count = doc.page_count
            meta = doc.metadata or {}
            first_page_obj: Optional[fitz.Page] = None

            for idx in range(page_count):
                page_num = idx + 1
                page = doc.load_page(idx)
                if idx == 0:
                    first_page_obj = page
                raw_text = self._extract_page_block_aware(page)
                used_ocr = False
                err_msg = ""

                needs_ocr = (
                    force_ocr
                    or (len(raw_text) < self.min_chars_per_page and len(page.get_images()) > 0)
                    or len(raw_text) < 20
                )

                if needs_ocr:
                    try:
                        pix = page.get_pixmap(dpi=self.ocr_dpi)
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        ocr_text, ocr_err = self.ocr.extract_text_from_image(img)
                        if ocr_text and len(ocr_text) > len(raw_text):
                            raw_text = self.postprocess_extracted_text(ocr_text)
                            used_ocr = True
                            ocr_pages_count += 1
                        elif ocr_err:
                            err_msg = ocr_err
                            warnings.append(f"Page {page_num}: {ocr_err}")
                    except Exception as exc:
                        err_msg = f"Failed rendering page {page_num} for OCR: {exc}"
                        warnings.append(err_msg)

                cleaned = re.sub(r"\n{3,}", "\n\n", raw_text).strip()
                pages.append(
                    PageText(
                        page_number=page_num,
                        text=cleaned,
                        used_ocr=used_ocr,
                        char_count=len(cleaned),
                        error=err_msg,
                    )
                )

            first_page_text = pages[0].text if pages else ""
            front_pages_text = "\n\n".join(
                f"[Page {p.page_number}]\n{p.text}" for p in pages[:2] if p.text.strip()
            )
            first_two = "\n".join(p.text for p in pages[:2])

            # Heuristic + embedded metadata baseline
            meta_title = self.normalize_unicode_and_math((meta.get("title") or "").strip())
            mt_low = meta_title.lower()
            if (
                not meta_title
                or mt_low.endswith((".pdf", ".doc", ".docx", ".tex"))
                or mt_low in {"untitled", "document", "paper", "manuscript"}
                or mt_low.startswith(("microsoft word", "draft of", "latex"))
            ):
                meta_title = self._infer_title_from_dict(first_page_obj) or self._infer_title_from_first_page(
                    first_page_text
                )

            meta_authors = self._sanitize_author_list(meta.get("author") or "")
            if not meta_authors:
                meta_authors = self._infer_authors_from_first_page(first_page_text, title=meta_title)

            meta_year = self._extract_year(
                (meta.get("creationDate") or "") + " " + (meta.get("modDate") or ""),
                first_page_text,
            )

            # Universal LLM extraction over pages 1-2 when configured; merge cleanly with heuristic fallback
            llm_title, llm_authors, llm_year = self._llm_extract_universal_metadata(front_pages_text)

            title = llm_title or meta_title
            authors = llm_authors or meta_authors
            pub_year = llm_year or meta_year
            abstract = self._extract_abstract(first_two)

        return ExtractedDocument(
            file_path=str(path),
            page_count=page_count,
            pages=pages,
            ocr_pages_count=ocr_pages_count,
            title=title,
            authors=authors,
            publication_year=pub_year,
            abstract=abstract,
            warnings=warnings,
        )

    @staticmethod
    def save_extracted_pages(extracted: ExtractedDocument, output_path: Path | str) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "file_path": extracted.file_path,
            "page_count": extracted.page_count,
            "ocr_pages_count": extracted.ocr_pages_count,
            "title": extracted.title,
            "authors": extracted.authors,
            "publication_year": extracted.publication_year,
            "abstract": extracted.abstract,
            "warnings": extracted.warnings,
            "pages": [asdict(p) for p in extracted.pages],
        }
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return out

    @staticmethod
    def load_extracted_pages(json_path: Path | str) -> list[PageText]:
        path = Path(json_path)
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        return [PageText(**p) for p in data.get("pages", [])]

    @staticmethod
    def serialize_pages_json(pages: list[PageText]) -> str:
        """Serialize extracted page texts cleanly for database persistence."""
        return json.dumps([asdict(p) for p in pages], ensure_ascii=False)

    @classmethod
    def load_pages_for_document(cls, doc_record: dict[str, Any]) -> list[PageText]:
        """Load extracted pages from disk JSON first, falling back to DB-stored pages_json."""
        extracted_path = doc_record.get("extracted_text_path") or ""
        if extracted_path:
            disk_pages = cls.load_extracted_pages(extracted_path)
            if disk_pages:
                return disk_pages
        raw_pages = doc_record.get("pages_json") or ""
        if raw_pages:
            try:
                parsed = json.loads(raw_pages)
                items = parsed.get("pages", parsed) if isinstance(parsed, dict) else parsed
                if isinstance(items, list):
                    return [PageText(**p) for p in items]
            except Exception:
                return []
        return []
