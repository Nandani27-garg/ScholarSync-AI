"""Research gap analysis engine operating strictly over the analyzed paper collection."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from config import LATEX_MATH_INSTRUCTION
from core.pdf_processor import PDFProcessor
from services.llm_service import LLMService

COLLECTION_SCOPE_DISCLAIMER = (
    "Scope Notice: These findings represent potential research gaps within the analyzed document "
    "collection only. They do not establish global novelty across all published literature."
)


@dataclass
class ResearchGapResult:
    paper_names: list[str]
    common_topics: list[str] = field(default_factory=list)
    frequent_methodologies: list[str] = field(default_factory=list)
    repeated_datasets_algorithms: list[str] = field(default_factory=list)
    author_limitations: list[dict[str, str]] = field(default_factory=list)
    potential_gaps: list[dict[str, str]] = field(default_factory=list)
    future_directions: list[str] = field(default_factory=list)
    suggested_questions: list[str] = field(default_factory=list)
    disclaimer: str = COLLECTION_SCOPE_DISCLAIMER
    raw_notes: str = ""
    success: bool = True
    error_message: str = ""


def format_gap_analysis_markdown(gap_result: ResearchGapResult) -> str:
    """Format a ResearchGapResult into readable Markdown for Saved Research persistence."""
    if gap_result.raw_notes:
        return f"{gap_result.raw_notes}\n\n*{gap_result.disclaimer}*"

    blocks: list[str] = []
    if gap_result.common_topics:
        blocks.append("### Common Topics\n" + "\n".join(f"- {t}" for t in gap_result.common_topics))
    if gap_result.frequent_methodologies:
        blocks.append(
            "### Frequent Methodologies\n" + "\n".join(f"- {m}" for m in gap_result.frequent_methodologies)
        )
    if gap_result.repeated_datasets_algorithms:
        blocks.append(
            "### Repeated Datasets & Algorithms\n"
            + "\n".join(f"- {d}" for d in gap_result.repeated_datasets_algorithms)
        )
    if gap_result.author_limitations:
        lim_lines = [
            f"- **[{lim.get('paper', '')}, {lim.get('page', '')}]** {lim.get('limitation', '')}"
            for lim in gap_result.author_limitations
        ]
        blocks.append("### Author-Identified Limitations\n" + "\n".join(lim_lines))
    if gap_result.potential_gaps:
        gap_parts = []
        for idx, g in enumerate(gap_result.potential_gaps, start=1):
            gap_parts.append(
                f"#### Gap {idx}: {g.get('gap_title', 'Potential Gap')}\n"
                f"- **Why Potentially Underexplored:** {g.get('why_underexplored', '')}\n"
                f"- **Supporting Evidence:** {g.get('supporting_evidence', '')}\n"
                f"- **Citations:** {g.get('citations', '')}"
            )
        blocks.append("### Potential Research Gaps\n" + "\n\n".join(gap_parts))
    if gap_result.future_directions:
        blocks.append(
            "### Potential Future Directions\n" + "\n".join(f"- {fd}" for fd in gap_result.future_directions)
        )
    if gap_result.suggested_questions:
        blocks.append(
            "### Suggested Research Questions\n" + "\n".join(f"- {sq}" for sq in gap_result.suggested_questions)
        )
    blocks.append(f"*{gap_result.disclaimer}*")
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


class ResearchGapEngine:
    """Identifies recurring patterns, author-noted limitations, and potential gaps in selected papers."""

    def __init__(self, llm_service: Optional[LLMService] = None) -> None:
        self.llm = llm_service or LLMService()

    @staticmethod
    def _build_collection_context(documents: list[dict[str, Any]]) -> str:
        budget_per_doc = max(4000, 26000 // max(1, len(documents)))
        blocks: list[str] = []
        for doc in documents:
            name = doc["original_filename"]
            extracted_path = doc.get("extracted_text_path") or ""
            pages = PDFProcessor.load_extracted_pages(extracted_path) if extracted_path else []
            if not pages:
                blocks.append(f"=== PAPER: {name} ===\nNo extracted text available.")
                continue

            # Prioritize opening pages (abstract/intro/methods) and closing pages (limitations/conclusion/future work)
            ordered_pages = []
            if len(pages) <= 4:
                ordered_pages = pages
            else:
                ordered_pages = pages[:2] + pages[-2:] + pages[2:-2]

            doc_lines = [f"=== PAPER: {name} ==="]
            used = 0
            for p in ordered_pages:
                if not p.text.strip():
                    continue
                snippet = f"[Page {p.page_number}]\n{p.text[:2200]}"
                if used + len(snippet) > budget_per_doc:
                    break
                doc_lines.append(snippet)
                used += len(snippet)
            blocks.append("\n".join(doc_lines))
        return "\n\n".join(blocks)

    def analyze(self, documents: list[dict[str, Any]]) -> ResearchGapResult:
        paper_names = [d["original_filename"] for d in documents]
        if not documents:
            return ResearchGapResult(
                paper_names=[],
                success=False,
                error_message="Select at least one indexed paper to analyze for research gaps.",
            )

        context = self._build_collection_context(documents)
        prompt = (
            "Analyze the following collection of research papers to surface patterns, limitations, "
            "and potential research gaps within THIS analyzed collection.\n"
            "CRITICAL RULES:\n"
            "1. Attach exact paper names and page citations like [paper.pdf, p. 5] to evidence.\n"
            "2. Do NOT claim that any gap is globally novel across all literature—frame all gaps as "
            "potential gaps or underexplored areas within the analyzed collection.\n"
            "3. Never fabricate citations or limitations not supported by the provided text.\n\n"
            f"{context}\n\n"
            "Return ONLY valid JSON with this schema:\n"
            "{\n"
            '  "common_topics": ["topic with [paper, p. X]", ...],\n'
            '  "frequent_methodologies": ["method with [paper, p. X]", ...],\n'
            '  "repeated_datasets_algorithms": ["dataset/algorithm with [paper, p. X]", ...],\n'
            '  "author_limitations": [\n'
            '    {"paper": "filename", "page": "p. X", "limitation": "stated limitation"}\n'
            "  ],\n"
            '  "potential_gaps": [\n'
            '    {\n'
            '      "gap_title": "short title",\n'
            '      "why_underexplored": "explanation grounded in analyzed collection",\n'
            '      "supporting_evidence": "evidence summary",\n'
            '      "citations": "[paper1, p. X], [paper2, p. Y]"\n'
            "    }\n"
            "  ],\n"
            '  "future_directions": ["direction with citation", ...],\n'
            '  "suggested_questions": ["research question 1", ...]\n'
            "}"
        )

        resp = self.llm.generate(
            prompt=prompt,
            system_prompt=(
                "You are ScholarSync AI. Identify potential research gaps strictly grounded in the "
                "provided papers. Never claim global novelty. "
                + LATEX_MATH_INSTRUCTION
            ),
            temperature=0.2,
            max_tokens=3000,
        )

        if not resp.success:
            return ResearchGapResult(
                paper_names=paper_names,
                success=False,
                error_message=resp.error_message,
            )

        parsed = _parse_json(resp.text)
        if not parsed:
            return ResearchGapResult(
                paper_names=paper_names,
                raw_notes=resp.text,
                success=True,
            )

        return ResearchGapResult(
            paper_names=paper_names,
            common_topics=[str(x) for x in (parsed.get("common_topics") or [])],
            frequent_methodologies=[str(x) for x in (parsed.get("frequent_methodologies") or [])],
            repeated_datasets_algorithms=[
                str(x) for x in (parsed.get("repeated_datasets_algorithms") or [])
            ],
            author_limitations=[
                {
                    "paper": str(item.get("paper", "")),
                    "page": str(item.get("page", "")),
                    "limitation": str(item.get("limitation", "")),
                }
                for item in (parsed.get("author_limitations") or [])
                if isinstance(item, dict)
            ],
            potential_gaps=[
                {
                    "gap_title": str(g.get("gap_title", "")),
                    "why_underexplored": str(g.get("why_underexplored", "")),
                    "supporting_evidence": str(g.get("supporting_evidence", "")),
                    "citations": str(g.get("citations", "")),
                }
                for g in (parsed.get("potential_gaps") or [])
                if isinstance(g, dict)
            ],
            future_directions=[str(x) for x in (parsed.get("future_directions") or [])],
            suggested_questions=[str(x) for x in (parsed.get("suggested_questions") or [])],
            disclaimer=COLLECTION_SCOPE_DISCLAIMER,
            success=True,
        )
