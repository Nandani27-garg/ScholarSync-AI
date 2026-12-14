"""Report assembly service with strict H3 body hierarchy and metadata-backed references."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from config import LATEX_MATH_INSTRUCTION
from core.comparison_engine import ComparisonResult
from core.research_gap_engine import COLLECTION_SCOPE_DISCLAIMER, ResearchGapResult
from core.summarizer import PaperSummaryResult
from services.llm_service import LLMService


@dataclass
class StructuredReport:
    title: str
    report_type: str
    project_name: str
    document_names: list[str]
    sections: list[tuple[str, str]] = field(default_factory=list)
    tables: list[dict[str, Any]] = field(default_factory=list)
    references: list[str] = field(default_factory=list)
    disclaimer: str = ""


def enforce_h3_hierarchy(text: str) -> str:
    """
    Normalize any Markdown H1 ('# ') or H2 ('## ') headings inside a report body to H3 ('### ')
    so body headings never clash with the H2 ('## ') container section titles.
    """
    if not text:
        return ""
    lines: list[str] = []
    for ln in text.splitlines():
        m = re.match(r"^\s*(#{1,2})\s+(.+?)\s*$", ln)
        if m:
            lines.append(f"### {m.group(2)}")
        else:
            lines.append(ln)
    return "\n".join(lines)


def build_references_from_documents(documents: list[dict[str, Any]]) -> list[str]:
    """Generate clean academic reference entries strictly from SQLite document metadata."""
    refs: list[str] = []
    for idx, doc in enumerate(documents, start=1):
        title = (doc.get("title") or "").strip() or doc.get("original_filename", "Untitled PDF")
        authors = (doc.get("authors") or "").strip() or "Author(s) not reported in PDF metadata"
        year = (doc.get("publication_year") or "").strip() or "Year not reported"
        fname = doc.get("original_filename", "")
        pages = doc.get("page_count", 0)
        refs.append(f"[{idx}] {authors} ({year}). \"{title}\". Source file: {fname} ({pages} pages).")
    return refs


class ReportService:
    """Builds export-ready structured research reports without fabricating references."""

    def __init__(self, llm_service: Optional[LLMService] = None) -> None:
        self.llm = llm_service or LLMService()

    def build_summary_report(
        self,
        project_name: str,
        documents: list[dict[str, Any]],
        summary: PaperSummaryResult,
    ) -> StructuredReport:
        sections: list[tuple[str, str]] = [
            ("Overall Summary", enforce_h3_hierarchy(summary.overall_summary or "Not available.")),
            ("Research Methodology", enforce_h3_hierarchy(summary.methodology or "Not reported.")),
        ]
        if (summary.datasets or "").strip():
            sections.append(("Datasets", enforce_h3_hierarchy(summary.datasets)))
        if summary.contributions:
            sections.append(("Key Contributions", "\n".join(f"- {c}" for c in summary.contributions)))
        if summary.key_findings:
            sections.append(("Key Findings", "\n".join(f"- {f}" for f in summary.key_findings)))
        if summary.limitations:
            sections.append(("Limitations", "\n".join(f"- {lim}" for lim in summary.limitations)))
        if summary.section_summaries:
            sec_blocks = [
                f"### {sec_name}\n{enforce_h3_hierarchy(sec_txt)}"
                for sec_name, sec_txt in summary.section_summaries.items()
            ]
            sections.append(("Section-Wise Summaries", "\n\n".join(sec_blocks)))

        return StructuredReport(
            title=f"Paper Summary Report: {summary.document_name}",
            report_type="Paper Summary",
            project_name=project_name,
            document_names=[summary.document_name],
            sections=sections,
            references=build_references_from_documents(documents),
            disclaimer="Generated from extracted paper text. Verify critical claims against the cited pages.",
        )

    def build_comparison_report(
        self,
        project_name: str,
        documents: list[dict[str, Any]],
        comparison: ComparisonResult,
    ) -> StructuredReport:
        sections: list[tuple[str, str]] = []
        if comparison.similarities:
            sections.append(("Key Similarities", "\n".join(f"- {s}" for s in comparison.similarities)))
        if comparison.differences:
            sections.append(("Key Differences", "\n".join(f"- {d}" for d in comparison.differences)))
        if comparison.raw_notes:
            sections.append(("Comparison Notes", enforce_h3_hierarchy(comparison.raw_notes)))

        tables = []
        if comparison.rows:
            tables.append({"title": "Cross-Paper Comparison Matrix", "rows": comparison.rows})

        return StructuredReport(
            title="Cross-Paper Comparison Report",
            report_type="Cross-Paper Comparison",
            project_name=project_name,
            document_names=comparison.paper_names,
            sections=sections,
            tables=tables,
            references=build_references_from_documents(documents),
            disclaimer="Values marked 'Not reported' were absent in the analyzed excerpts.",
        )

    def build_gap_report(
        self,
        project_name: str,
        documents: list[dict[str, Any]],
        gap_result: ResearchGapResult,
    ) -> StructuredReport:
        sections: list[tuple[str, str]] = []
        if gap_result.common_topics:
            sections.append(("Common Research Topics", "\n".join(f"- {t}" for t in gap_result.common_topics)))
        if gap_result.frequent_methodologies:
            sections.append(
                ("Frequently Used Methodologies", "\n".join(f"- {m}" for m in gap_result.frequent_methodologies))
            )
        if gap_result.repeated_datasets_algorithms:
            sections.append(
                (
                    "Repeated Datasets & Algorithms",
                    "\n".join(f"- {d}" for d in gap_result.repeated_datasets_algorithms),
                )
            )
        if gap_result.author_limitations:
            lim_lines = [
                f"- [{x.get('paper', '')}, {x.get('page', '')}] {x.get('limitation', '')}"
                for x in gap_result.author_limitations
            ]
            sections.append(("Author-Identified Limitations", "\n".join(lim_lines)))
        if gap_result.potential_gaps:
            gap_lines = []
            for idx, g in enumerate(gap_result.potential_gaps, start=1):
                gap_lines.append(
                    f"### Gap {idx}: {g.get('gap_title', 'Potential Gap')}\n"
                    f"- **Why Underexplored:** {g.get('why_underexplored', '')}\n"
                    f"- **Supporting Evidence:** {g.get('supporting_evidence', '')}\n"
                    f"- **Citations:** {g.get('citations', '')}"
                )
            sections.append(("Potential Research Gaps (Within Analyzed Collection)", "\n\n".join(gap_lines)))
        if gap_result.suggested_questions:
            sections.append(
                ("Suggested Research Questions", "\n".join(f"- {q}" for q in gap_result.suggested_questions))
            )
        if gap_result.raw_notes:
            sections.append(("Additional Analysis Notes", enforce_h3_hierarchy(gap_result.raw_notes)))

        return StructuredReport(
            title="Research Gap Analysis Report",
            report_type="Research Gap Analysis",
            project_name=project_name,
            document_names=gap_result.paper_names,
            sections=sections,
            references=build_references_from_documents(documents),
            disclaimer=COLLECTION_SCOPE_DISCLAIMER,
        )

    def build_cited_qa_report(
        self,
        project_name: str,
        documents: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        session_title: str = "Cited Q&A Session",
    ) -> StructuredReport:
        sections: list[tuple[str, str]] = []
        q_num = 0
        last_q = ""
        for msg in messages:
            if msg["role"] == "user":
                q_num += 1
                last_q = msg["content"]
            elif msg["role"] == "assistant":
                cites = msg.get("citations") or []
                cite_lines = [
                    f"- [{c.get('document_name', '')}, p. {c.get('page_number', '')}] "
                    f"(sim={c.get('similarity', 0):.2f}): {str(c.get('passage', ''))[:240]}..."
                    for c in cites
                ]
                ver_status = (msg.get("verification") or {}).get("overall_status", "Not checked")
                answer_clean = enforce_h3_hierarchy(msg["content"])
                body = (
                    f"### Question\n{last_q}\n\n"
                    f"### Grounded Answer (Verification: {ver_status})\n{answer_clean}\n\n"
                    + ("### Retrieved Evidence\n" + "\n".join(cite_lines) if cite_lines else "")
                )
                sections.append((f"Q&A Item {q_num or len(sections) + 1}", body))

        return StructuredReport(
            title=f"Cited Research Q&A Report: {session_title}",
            report_type="Cited Q&A Report",
            project_name=project_name,
            document_names=[d["original_filename"] for d in documents],
            sections=sections or [("Transcript", "No Q&A messages found in this session.")],
            references=build_references_from_documents(documents),
            disclaimer="Answers reflect retrieved passages from the listed documents and require human verification.",
        )

    def generate_literature_review_draft(
        self,
        project_name: str,
        documents: list[dict[str, Any]],
        topic_focus: str = "",
    ) -> tuple[Optional[StructuredReport], str]:
        if not documents:
            return None, "Select at least one indexed paper to generate a literature review draft."

        from core.pdf_processor import PDFProcessor

        budget = max(3500, 24000 // len(documents))
        digests = []
        for doc in documents:
            pages = PDFProcessor.load_extracted_pages(doc.get("extracted_text_path") or "")
            excerpt_parts = []
            used = 0
            for p in pages:
                if not p.text.strip():
                    continue
                chunk = f"[Page {p.page_number}]\n{p.text[:1800]}"
                if used + len(chunk) > budget:
                    break
                excerpt_parts.append(chunk)
                used += len(chunk)
            digests.append(f"=== {doc['original_filename']} ===\n" + "\n".join(excerpt_parts))

        prompt = (
            "Write a structured Literature Review DRAFT synthesizing the following uploaded papers.\n"
            f"Focus / Theme: {topic_focus or 'General synthesis of themes, methodologies, findings, and limitations'}\n\n"
            "STRICT RULES:\n"
            "1. Cite claims inline using [Filename, p. X].\n"
            "2. Only discuss papers and findings present in the excerpts below.\n"
            "3. Never fabricate citations, external papers, or experimental numbers.\n"
            "4. Use '### ' (Markdown H3) for ALL section headings inside the report body "
            "(e.g., '### Thematic Overview', '### Methodological Trends', '### Comparative Findings', '### Open Gaps'). "
            "Never use '#' or '##' headings inside the body.\n\n"
            + "\n\n".join(digests)
        )

        resp = self.llm.generate(
            prompt=prompt,
            system_prompt=(
                "You are ScholarSync AI. Draft an academic literature review strictly grounded in the "
                "provided document excerpts. Always use ### (H3) for body section headings and label uncertainties clearly. "
                + LATEX_MATH_INSTRUCTION
            ),
            temperature=0.2,
            max_tokens=2800,
        )
        if not resp.success:
            return None, resp.error_message

        disclaimer = (
            "IMPORTANT — AI-GENERATED LITERATURE REVIEW DRAFT: This draft was synthesized by AI from "
            "the uploaded documents and REQUIRES thorough human academic review, editing, and verification "
            "before submission or publication."
        )
        normalized_body = enforce_h3_hierarchy(resp.text)
        report = StructuredReport(
            title=f"Literature Review Draft — {project_name}",
            report_type="Literature Review Draft (Human Review Required)",
            project_name=project_name,
            document_names=[d["original_filename"] for d in documents],
            sections=[("Literature Review Draft", normalized_body)],
            references=build_references_from_documents(documents),
            disclaimer=disclaimer,
        )
        return report, ""
