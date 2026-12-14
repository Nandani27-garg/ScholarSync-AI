"""Cross-paper comparison engine extracting structured dimensions with citations."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from config import LATEX_MATH_INSTRUCTION
from core.pdf_processor import PDFProcessor
from services.llm_service import LLMService

COMPARISON_DIMENSIONS = [
    ("objectives", "Research Objectives"),
    ("methodologies", "Methodologies"),
    ("algorithms", "Algorithms / Models"),
    ("datasets", "Datasets"),
    ("evaluation_metrics", "Evaluation Metrics"),
    ("reported_performance", "Reported Performance"),
    ("key_findings", "Key Findings"),
    ("limitations", "Limitations"),
    ("future_directions", "Future Research Directions"),
]


@dataclass
class ComparisonResult:
    paper_names: list[str]
    rows: list[dict[str, Any]] = field(default_factory=list)
    similarities: list[str] = field(default_factory=list)
    differences: list[str] = field(default_factory=list)
    raw_notes: str = ""
    success: bool = True
    error_message: str = ""


def format_comparison_markdown(comp_res: ComparisonResult) -> str:
    """Format a ComparisonResult into readable Markdown (matrix table, similarities, differences)."""
    blocks: list[str] = []
    if comp_res.rows:
        headers = list(comp_res.rows[0].keys())
        header_line = "| " + " | ".join(str(h) for h in headers) + " |"
        sep_line = "| " + " | ".join("---" for _ in headers) + " |"
        body_lines = [
            "| "
            + " | ".join(str(r.get(h, "Not reported")).replace("\n", " ").replace("|", "\\|") for h in headers)
            + " |"
            for r in comp_res.rows
        ]
        blocks.append("### Structured Comparison Matrix\n" + "\n".join([header_line, sep_line] + body_lines))
    elif comp_res.raw_notes:
        blocks.append(comp_res.raw_notes)

    if comp_res.similarities:
        blocks.append("### Key Similarities\n" + "\n".join(f"- {s}" for s in comp_res.similarities))
    if comp_res.differences:
        blocks.append("### Key Differences\n" + "\n".join(f"- {d}" for d in comp_res.differences))
    return "\n\n".join(blocks)


def _parse_json(raw: str) -> Optional[dict[str, Any]]:
    cleaned = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"(\{.*\})", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(1)
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


class ComparisonEngine:
    """Compares two or more research papers across standardized research dimensions."""

    def __init__(self, llm_service: Optional[LLMService] = None) -> None:
        self.llm = llm_service or LLMService()

    @staticmethod
    def _build_paper_digest(doc_record: dict[str, Any], max_chars: int = 11000) -> str:
        name = doc_record["original_filename"]
        extracted_path = doc_record.get("extracted_text_path") or ""
        pages = PDFProcessor.load_extracted_pages(extracted_path) if extracted_path else []
        if not pages:
            return f"=== PAPER: {name} ===\nNo extracted text available."

        pieces = [f"=== PAPER: {name} (Pages: {len(pages)}) ==="]
        used = 0
        for p in pages:
            if not p.text.strip():
                continue
            chunk = f"[Page {p.page_number}]\n{p.text[:2500]}"
            if used + len(chunk) > max_chars:
                break
            pieces.append(chunk)
            used += len(chunk)
        return "\n".join(pieces)

    def compare(self, documents: list[dict[str, Any]]) -> ComparisonResult:
        paper_names = [d["original_filename"] for d in documents]
        if len(documents) < 2:
            return ComparisonResult(
                paper_names=paper_names,
                success=False,
                error_message="Select at least two indexed papers to compare.",
            )

        per_paper_budget = max(4500, 26000 // len(documents))
        digests = [self._build_paper_digest(d, max_chars=per_paper_budget) for d in documents]
        dim_keys = [k for k, _ in COMPARISON_DIMENSIONS]

        prompt = (
            "Compare the following research papers strictly based on the provided page-tagged excerpts.\n"
            "Rules:\n"
            "1. For every paper and every dimension, include page citations like (p. 4).\n"
            "2. If a dimension is not present in a paper's text, write exactly 'Not reported'.\n"
            "3. Never invent accuracy scores, metrics, datasets, or experimental outcomes.\n\n"
            + "\n\n".join(digests)
            + "\n\nReturn ONLY valid JSON with this exact schema:\n"
            "{\n"
            '  "papers": {\n'
            '    "<exact_filename>": {\n'
            + ",\n".join(f'      "{k}": "value with (p. X) or Not reported"' for k in dim_keys)
            + "\n    }\n"
            "  },\n"
            '  "similarities": ["similarity 1 citing papers & pages", ...],\n'
            '  "differences": ["difference 1 citing papers & pages", ...]\n'
            "}"
        )

        resp = self.llm.generate(
            prompt=prompt,
            system_prompt=(
                "You are ScholarSync AI. Perform objective cross-paper scientific comparison. "
                "Mark missing values as 'Not reported' and never fabricate metrics. "
                + LATEX_MATH_INSTRUCTION
            ),
            temperature=0.1,
            max_tokens=3000,
        )

        if not resp.success:
            return ComparisonResult(
                paper_names=paper_names,
                success=False,
                error_message=resp.error_message,
            )

        parsed = _parse_json(resp.text)
        if not parsed or "papers" not in parsed:
            return ComparisonResult(
                paper_names=paper_names,
                raw_notes=resp.text,
                success=True,
            )

        papers_data = parsed.get("papers") or {}
        rows: list[dict[str, Any]] = []
        for dim_key, dim_label in COMPARISON_DIMENSIONS:
            row: dict[str, Any] = {"Dimension": dim_label}
            for name in paper_names:
                p_info = papers_data.get(name)
                if p_info is None:
                    # Try case-insensitive fallback match
                    for k_name, v_info in papers_data.items():
                        if k_name.lower() == name.lower():
                            p_info = v_info
                            break
                val = (p_info or {}).get(dim_key, "Not reported")
                row[name] = str(val).strip() or "Not reported"
            rows.append(row)

        return ComparisonResult(
            paper_names=paper_names,
            rows=rows,
            similarities=[str(s) for s in (parsed.get("similarities") or [])],
            differences=[str(d) for d in (parsed.get("differences") or [])],
            success=True,
        )
