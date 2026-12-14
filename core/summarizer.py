"""Section-wise research paper summarization grounded in extracted PDF pages."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from config import LATEX_MATH_INSTRUCTION
from core.pdf_processor import PDFProcessor
from database.models import PageText
from services.llm_service import LLMService

TARGET_SECTIONS = [
    "Abstract",
    "Introduction",
    "Literature Review",
    "Methodology",
    "Proposed Method",
    "Experimental Results",
    "Discussion",
    "Limitations",
    "Conclusion",
    "Future Work",
]

# Require heading-like termination (end of line or ': / - / —' subtitle) so prose sentences
# like "Results show that..." are not misclassified as section headings.
_SECTION_PATTERNS: list[tuple[str, str]] = [
    ("Abstract", r"^(?:\d+\.?\s*)?abstract(?:\s*[:\-–—].*)?$"),
    ("Introduction", r"^(?:[ivx\d]+(?:\.\d+)*\.?\s*)?introduction(?:\s*[:\-–—].*)?$"),
    (
        "Literature Review",
        r"^(?:[ivx\d]+(?:\.\d+)*\.?\s*)?(?:literature review|related work|background)(?:\s*[:\-–—].*)?$",
    ),
    (
        "Methodology",
        r"^(?:[ivx\d]+(?:\.\d+)*\.?\s*)?(?:methodology|methods|materials and methods|research design)(?:\s*[:\-–—].*)?$",
    ),
    (
        "Proposed Method",
        r"^(?:[ivx\d]+(?:\.\d+)*\.?\s*)?(?:proposed method|proposed approach|architecture|system design|framework)(?:\s*[:\-–—].*)?$",
    ),
    (
        "Experimental Results",
        r"^(?:[ivx\d]+(?:\.\d+)*\.?\s*)?(?:experimental results|experiments|results|evaluation|empirical results)(?:\s*[:\-–—].*)?$",
    ),
    ("Discussion", r"^(?:[ivx\d]+(?:\.\d+)*\.?\s*)?discussion(?:\s*[:\-–—].*)?$"),
    ("Limitations", r"^(?:[ivx\d]+(?:\.\d+)*\.?\s*)?(?:limitations|threats to validity)(?:\s*[:\-–—].*)?$"),
    (
        "Conclusion",
        r"^(?:[ivx\d]+(?:\.\d+)*\.?\s*)?(?:conclusion|conclusions|concluding remarks)(?:\s*[:\-–—].*)?$",
    ),
    (
        "Future Work",
        r"^(?:[ivx\d]+(?:\.\d+)*\.?\s*)?(?:future work|future directions|future research)(?:\s*[:\-–—].*)?$",
    ),
]

_CONCEPTUAL_INDICATORS = (
    "conceptual",
    "survey",
    "review paper",
    "literature review",
    "systematic review",
    "theoretical",
    "position paper",
    "taxonomy",
    "not applicable",
    "no empirical dataset",
    "no experimental dataset",
)

_EMPTY_DATASET_MARKERS = {
    "",
    "not reported",
    "not reported.",
    "not reported in the extracted text",
    "not reported in the extracted text.",
    "none",
    "n/a",
    "na",
}


@dataclass
class DetectedSection:
    name: str
    start_page: int
    end_page: int
    text: str


@dataclass
class PaperSummaryResult:
    document_id: int
    document_name: str
    detected_sections: list[DetectedSection] = field(default_factory=list)
    used_fallback_segmentation: bool = False
    paper_type: str = "empirical"  # empirical | conceptual
    overall_summary: str = ""
    section_summaries: dict[str, str] = field(default_factory=dict)
    contributions: list[str] = field(default_factory=list)
    methodology: str = ""
    datasets: str = ""
    key_findings: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    success: bool = True
    error_message: str = ""


def _escape_unescaped_latex_in_json(raw: str) -> str:
    """
    Escape single LaTeX backslashes inside JSON strings (e.g. '\\alpha', '\\text', '\\frac')
    while preserving valid JSON escapes ('\\"', '\\\\', '\\/', '\\n', '\\uXXXX').
    """
    out: list[str] = []
    i = 0
    n = len(raw)
    while i < n:
        ch = raw[i]
        if ch != "\\":
            out.append(ch)
            i += 1
            continue

        # Count consecutive backslashes
        j = i
        while j < n and raw[j] == "\\":
            j += 1
        bs_count = j - i
        next_ch = raw[j] if j < n else ""
        after_ch = raw[j + 1] if (j + 1) < n else ""

        if bs_count % 2 == 0:
            # Already an even number of backslashes
            out.append(raw[i:j])
            i = j
            continue

        # Odd number of backslashes: check if it's a genuine JSON escape
        is_valid_json_escape = False
        if next_ch in ('"', "/"):
            is_valid_json_escape = True
        elif next_ch == "u" and j + 4 < n and re.match(r"^[0-9a-fA-F]{4}$", raw[j + 1 : j + 5]):
            is_valid_json_escape = True
        elif next_ch in ("n", "r", "t", "b", "f") and not after_ch.isalpha():
            # Keep \n, \t, etc. when not starting a LaTeX command like \text, \frac, \beta, \nabla, \right
            is_valid_json_escape = True

        if is_valid_json_escape:
            out.append(raw[i : j + 1])
            i = j + 1
        else:
            # Double the trailing single backslash so json.loads preserves the LaTeX backslash
            out.append(raw[i:j] + "\\")
            i = j
    return "".join(out)


def _extract_fields_fallback(text: str) -> Optional[dict[str, Any]]:
    """Best-effort field extractor if LLM JSON was truncated near the end."""
    out: dict[str, Any] = {}
    for key in ("paper_type", "overall_summary", "methodology", "datasets"):
        m = re.search(
            rf'"{key}"\s*:\s*"((?:[^"\\]|\\.)*)"',
            text,
            flags=re.DOTALL,
        )
        if m:
            val = m.group(1).replace('\\"', '"').replace("\\n", "\n")
            out[key] = val

    for list_key in ("contributions", "key_findings", "limitations"):
        m = re.search(rf'"{list_key}"\s*:\s*\[(.*?)\]', text, flags=re.DOTALL)
        if m:
            items = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1), flags=re.DOTALL)
            out[list_key] = [it.replace('\\"', '"').replace("\\n", "\n") for it in items]

    sec_m = re.search(r'"section_summaries"\s*:\s*\{(.*?)\}', text, flags=re.DOTALL)
    if sec_m:
        pairs = re.findall(
            r'"((?:[^"\\]|\\.)+)"\s*:\s*"((?:[^"\\]|\\.)*)"',
            sec_m.group(1),
            flags=re.DOTALL,
        )
        if pairs:
            out["section_summaries"] = {
                k.replace('\\"', '"'): v.replace('\\"', '"').replace("\\n", "\n")
                for k, v in pairs
            }

    return out if ("overall_summary" in out or "section_summaries" in out) else None


def _parse_json_object(raw: str) -> Optional[dict[str, Any]]:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None

    # Strip leading/trailing markdown code fences (greedy between first fence and closing fence)
    fence = re.search(r"```(?:json|JSON)?\s*\n?(.*?)\n?\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1).strip()
    else:
        cleaned = re.sub(r"^```(?:json|JSON)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    # Slice from first '{' to last '}' if surrounded by preamble/postscript text,
    # keeping full tail from first '{' as fallback if JSON was truncated before its outer '}'.
    first_brace = cleaned.find("{")
    if first_brace == -1:
        return None
    full_from_first = cleaned[first_brace:]
    last_brace = full_from_first.rfind("}")
    sliced = full_from_first[: last_brace + 1] if last_brace != -1 else full_from_first

    candidates = [
        sliced,
        re.sub(r",\s*([}\]])", r"\1", _escape_unescaped_latex_in_json(sliced)),
    ]
    if full_from_first != sliced:
        candidates.append(re.sub(r",\s*([}\]])", r"\1", _escape_unescaped_latex_in_json(full_from_first)))

    for cand in candidates:
        try:
            data = json.loads(cand)
            if isinstance(data, dict):
                return data
        except Exception:
            continue

    # Last-resort structured field extraction on full_from_first so truncated outer JSON still recovers all fields
    return _extract_fields_fallback(_escape_unescaped_latex_in_json(full_from_first))


def format_summary_markdown(result: PaperSummaryResult) -> str:
    """Format a PaperSummaryResult into readable Markdown for persistence and Saved Research display."""
    lines: list[str] = [f"### Overall Summary\n{result.overall_summary or 'Not available.'}"]
    if result.methodology:
        lines.append(f"### Methodology\n{result.methodology}")
    if result.datasets and result.datasets.strip().lower() not in _EMPTY_DATASET_MARKERS:
        lines.append(f"### Datasets\n{result.datasets}")
    if result.contributions:
        lines.append("### Key Contributions\n" + "\n".join(f"- {c}" for c in result.contributions))
    if result.key_findings:
        lines.append("### Key Findings\n" + "\n".join(f"- {f}" for f in result.key_findings))
    if result.limitations:
        lines.append("### Limitations\n" + "\n".join(f"- {lim}" for lim in result.limitations))
    if result.section_summaries:
        sec_blocks = [f"**{name}:** {txt}" for name, txt in result.section_summaries.items()]
        lines.append("### Section-Wise Summaries\n" + "\n\n".join(sec_blocks))
    return "\n\n".join(lines)


class PaperSummarizer:
    """Detects document sections and generates grounded structured summaries."""

    def __init__(self, llm_service: Optional[LLMService] = None) -> None:
        self.llm = llm_service or LLMService()

    @staticmethod
    def _merge_consecutive_sections(sections: list[DetectedSection]) -> list[DetectedSection]:
        if not sections:
            return []
        merged: list[DetectedSection] = [sections[0]]
        for sec in sections[1:]:
            prev = merged[-1]
            if sec.name == prev.name:
                combined_text = (prev.text.rstrip() + "\n\n" + sec.text.lstrip()).strip()
                merged[-1] = DetectedSection(
                    name=prev.name,
                    start_page=prev.start_page,
                    end_page=max(prev.end_page, sec.end_page),
                    text=combined_text,
                )
            else:
                merged.append(sec)
        return merged

    @classmethod
    def detect_sections(cls, pages: list[PageText]) -> tuple[list[DetectedSection], bool]:
        """
        Identify standard academic sections from extracted pages, merging consecutive
        segments with identical canonical labels. Falls back to page-range segments
        when explicit headings are missing.
        """
        if not pages:
            return [], True

        sections: list[DetectedSection] = []
        current_name = "Front Matter / Opening"
        current_start = pages[0].page_number
        current_end = pages[0].page_number
        buffer_lines: list[str] = []

        for page in pages:
            lines = (page.text or "").splitlines()
            for line in lines:
                stripped = line.strip()
                if not stripped:
                    continue
                matched_section: Optional[str] = None
                if len(stripped) <= 75 and not stripped.endswith("."):
                    lower_line = stripped.lower()
                    for sec_name, pat in _SECTION_PATTERNS:
                        if re.match(pat, lower_line):
                            matched_section = sec_name
                            break
                if matched_section:
                    body = "\n".join(buffer_lines).strip()
                    if body:
                        sections.append(
                            DetectedSection(
                                name=current_name,
                                start_page=current_start,
                                end_page=current_end,
                                text=body,
                            )
                        )
                    current_name = matched_section
                    current_start = page.page_number
                    current_end = page.page_number
                    buffer_lines = []
                else:
                    current_end = page.page_number
                    buffer_lines.append(stripped)

        tail = "\n".join(buffer_lines).strip()
        if tail:
            sections.append(
                DetectedSection(
                    name=current_name,
                    start_page=current_start,
                    end_page=current_end,
                    text=tail,
                )
            )

        sections = cls._merge_consecutive_sections(sections)

        standard_hits = [s for s in sections if s.name in TARGET_SECTIONS]
        if len(standard_hits) < 2:
            fallback: list[DetectedSection] = []
            step = max(1, (len(pages) + 3) // 4)
            for idx in range(0, len(pages), step):
                group = pages[idx : idx + step]
                p_start = group[0].page_number
                p_end = group[-1].page_number
                txt = "\n\n".join(
                    f"[Page {p.page_number}]\n{p.text}" for p in group if p.text.strip()
                )
                if txt.strip():
                    label = f"Pages {p_start}-{p_end}" if p_start != p_end else f"Page {p_start}"
                    fallback.append(
                        DetectedSection(name=label, start_page=p_start, end_page=p_end, text=txt)
                    )
            return fallback, True

        return sections, False

    @staticmethod
    def _normalize_datasets_field(
        raw_datasets: str,
        paper_type: str,
        overall_summary: str,
        methodology: str,
        full_text: str,
    ) -> str:
        ds = (raw_datasets or "").strip()
        ds_low = ds.lower()
        ptype = (paper_type or "").strip().lower()
        combined_meta = f"{ptype} {ds_low} {overall_summary.lower()} {methodology.lower()}"

        if any(ind in ds_low for ind in _CONCEPTUAL_INDICATORS):
            return "Not applicable (Conceptual / Review Paper)"

        if ds_low in _EMPTY_DATASET_MARKERS:
            # Check if the paper appears to be conceptual/survey/review rather than empirical
            is_conceptual = ptype == "conceptual" or any(
                kw in combined_meta
                for kw in ("conceptual", "survey", "literature review", "systematic review", "theoretical", "taxonomy", "position paper")
            )
            if is_conceptual or not re.search(r"\b(?:dataset|benchmark|corpus|train(?:ing)? set|test set)\b", full_text.lower()):
                return "Not applicable (Conceptual / Review Paper)"
            return ""
        return ds

    def summarize(
        self,
        document_id: int,
        document_name: str,
        pages: Optional[list[PageText]] = None,
        extracted_text_path: str = "",
    ) -> PaperSummaryResult:
        if pages is None and extracted_text_path:
            pages = PDFProcessor.load_extracted_pages(extracted_text_path)
        pages = pages or []
        if not pages:
            return PaperSummaryResult(
                document_id=document_id,
                document_name=document_name,
                success=False,
                error_message="No extracted text found for this document.",
            )

        detected, used_fallback = self.detect_sections(pages)
        section_blocks = []
        total_chars = 0
        max_chars = 28000
        for sec in detected:
            page_ref = (
                f"p. {sec.start_page}"
                if sec.start_page == sec.end_page
                else f"pp. {sec.start_page}-{sec.end_page}"
            )
            excerpt = sec.text[:4000]
            block = f"### SECTION: {sec.name} ({page_ref})\n{excerpt}"
            if total_chars + len(block) > max_chars:
                break
            section_blocks.append(block)
            total_chars += len(block)

        prompt = (
            f"Analyze the following extracted sections from the research paper '{document_name}'.\n"
            "Remain strictly grounded in the text below. Do not invent findings, metrics, datasets, "
            "or claims not present in the paper. Attach page references like (p. X).\n\n"
            "ANTI-REPETITION & FIELD ROLES:\n"
            "- overall_summary: High-level 1-paragraph synthesis of problem, approach, and impact (do not copy bullet items verbatim).\n"
            "- contributions: Novel artifacts, architectures, or conceptual frameworks introduced.\n"
            "- methodology: Concrete workflow, algorithms, or analytical design (focus on HOW it works).\n"
            "- paper_type: 'empirical' if experiments/datasets are evaluated, or 'conceptual' if it is a survey, review, theoretical, or position paper.\n"
            "- datasets: List specific datasets/benchmarks used with page refs; if the paper is conceptual/review with no experimental datasets, return exactly 'Not applicable (Conceptual / Review Paper)'.\n"
            "- key_findings: Specific quantitative outcomes or analytical conclusions (do NOT repeat methodology or limitations here).\n"
            "- limitations: Explicit constraints, assumptions, or failure modes (do NOT repeat key findings here).\n"
            "- section_summaries: Distinct, section-specific details for each section—avoid repeating identical sentences already placed in key_findings or limitations.\n\n"
            + "\n\n".join(section_blocks)
            + "\n\nReturn ONLY valid JSON with these exact keys:\n"
            "{\n"
            '  "paper_type": "empirical or conceptual",\n'
            '  "overall_summary": "concise 1-paragraph summary with page refs",\n'
            '  "section_summaries": {"<Section Name>": "distinct section summary with page refs"},\n'
            '  "contributions": ["item 1 (p. X)", ...],\n'
            '  "methodology": "summary of methodology with page refs",\n'
            '  "datasets": "datasets used with page refs OR Not applicable (Conceptual / Review Paper)",\n'
            '  "key_findings": ["finding 1 (p. X)", ...],\n'
            '  "limitations": ["limitation 1 (p. X)", ...]\n'
            "}"
        )

        resp = self.llm.generate(
            prompt=prompt,
            system_prompt=(
                "You are ScholarSync AI. Summarize research papers strictly from the provided text. "
                "Keep each output section distinct without repeating identical sentences across fields, "
                "and never fabricate results, statistics, or datasets. "
                + LATEX_MATH_INSTRUCTION
            ),
            temperature=0.15,
            max_tokens=4096,
        )

        if not resp.success:
            return PaperSummaryResult(
                document_id=document_id,
                document_name=document_name,
                detected_sections=detected,
                used_fallback_segmentation=used_fallback,
                success=False,
                error_message=resp.error_message,
            )

        parsed = _parse_json_object(resp.text)
        if not parsed:
            return PaperSummaryResult(
                document_id=document_id,
                document_name=document_name,
                detected_sections=detected,
                used_fallback_segmentation=used_fallback,
                overall_summary=resp.text,
                success=True,
            )

        overall_summary = str(parsed.get("overall_summary", ""))
        methodology = str(parsed.get("methodology", "Not reported"))
        paper_type = str(parsed.get("paper_type", "empirical")).strip().lower()
        full_text = "\n".join(p.text for p in pages)
        datasets = self._normalize_datasets_field(
            raw_datasets=str(parsed.get("datasets", "")),
            paper_type=paper_type,
            overall_summary=overall_summary,
            methodology=methodology,
            full_text=full_text,
        )

        def _as_list(val: Any) -> list[str]:
            if isinstance(val, list):
                return [str(x).strip() for x in val if str(x).strip()]
            if isinstance(val, str) and val.strip():
                return [val.strip()]
            return []

        raw_sec = parsed.get("section_summaries") or {}
        sec_dict: dict[str, str] = {}
        if isinstance(raw_sec, dict):
            sec_dict = {str(k): str(v) for k, v in raw_sec.items() if str(v).strip()}

        return PaperSummaryResult(
            document_id=document_id,
            document_name=document_name,
            detected_sections=detected,
            used_fallback_segmentation=used_fallback,
            paper_type=paper_type,
            overall_summary=overall_summary,
            section_summaries=sec_dict,
            contributions=_as_list(parsed.get("contributions")),
            methodology=methodology,
            datasets=datasets,
            key_findings=_as_list(parsed.get("key_findings")),
            limitations=_as_list(parsed.get("limitations")),
            success=True,
        )
