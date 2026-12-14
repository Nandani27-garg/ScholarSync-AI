"""Tests for Paper Summarizer improvements: segment merging, conceptual datasets, anti-repetition prompt, and Saved Research persistence."""

from __future__ import annotations

import json
from pathlib import Path

from core.summarizer import PaperSummarizer, format_summary_markdown
from database.db_manager import DatabaseManager
from database.models import PageText
from services.llm_service import LLMService
from tests.conftest import MockLLMProvider


def test_detect_sections_merges_consecutive_duplicate_labels():
    pages = [
        PageText(
            page_number=1,
            text=(
                "Abstract\nThis paper introduces a new pipeline.\n"
                "1. Introduction\nBackground details.\n"
                "3. Proposed Method\nFirst part of method."
            ),
        ),
        PageText(
            page_number=2,
            text=(
                "3.1 Architecture\nSecond part of proposed method.\n"
                "4. Experimental Results\nTable 1 shows initial scores.\n"
                "Results indicate that latency dropped by 15%.\n"
                "4.1 Evaluation\nAdditional benchmark outcomes."
            ),
        ),
    ]

    sections, used_fallback = PaperSummarizer.detect_sections(pages)
    assert used_fallback is False
    names = [s.name for s in sections]
    # Adjacent Proposed Method + Architecture and Experimental Results + Evaluation are merged
    assert names == ["Abstract", "Introduction", "Proposed Method", "Experimental Results"]
    proposed = next(s for s in sections if s.name == "Proposed Method")
    assert proposed.start_page == 1
    assert proposed.end_page == 2
    assert "First part of method." in proposed.text
    assert "Second part of proposed method." in proposed.text
    exp = next(s for s in sections if s.name == "Experimental Results")
    assert "Additional benchmark outcomes." in exp.text


def test_conceptual_paper_datasets_handled_without_not_reported_clutter():
    pages = [
        PageText(
            page_number=1,
            text=(
                "Abstract\nThis literature review surveys conceptual frameworks for autonomous agents.\n"
                "1. Introduction\nWe present a taxonomy of reasoning paradigms.\n"
                "5. Conclusion\nConceptual alignment remains open."
            ),
        )
    ]
    mock_provider = MockLLMProvider(
        json.dumps(
            {
                "paper_type": "conceptual",
                "overall_summary": "A conceptual survey and taxonomy of reasoning agents (p. 1).",
                "section_summaries": {"Abstract": "Introduces the survey scope (p. 1)."},
                "contributions": ["Taxonomy of reasoning paradigms (p. 1)"],
                "methodology": "Qualitative thematic synthesis of literature (p. 1).",
                "datasets": "Not reported in the extracted text",
                "key_findings": ["Three primary agent paradigms emerge (p. 1)"],
                "limitations": ["No quantitative meta-analysis performed (p. 1)"],
            }
        )
    )
    summarizer = PaperSummarizer(LLMService(provider=mock_provider))
    res = summarizer.summarize(document_id=1, document_name="survey.pdf", pages=pages)

    assert res.success is True
    assert res.datasets == "Not applicable (Conceptual / Review Paper)"
    # Verify anti-repetition instructions were included in the prompt
    assert "ANTI-REPETITION" in mock_provider.calls[0]["prompt"]


def test_save_summary_persists_to_saved_research_db(tmp_path: Path):
    db = DatabaseManager(tmp_path / "sum_save.db")
    pages = [
        PageText(
            page_number=1,
            text="Abstract\nEmpirical study on PubMedQA.\n1. Introduction\nIntro.\n2. Conclusion\nDone.",
        )
    ]
    mock_provider = MockLLMProvider(
        json.dumps(
            {
                "paper_type": "empirical",
                "overall_summary": "Evaluates clinical QA (p. 1).",
                "section_summaries": {"Abstract": "Summarizes clinical QA goal (p. 1)."},
                "contributions": ["Clinical QA benchmark analysis (p. 1)"],
                "methodology": "Dense retrieval over PubMedQA (p. 1).",
                "datasets": "PubMedQA (p. 1)",
                "key_findings": ["86.4% accuracy achieved (p. 1)"],
                "limitations": ["Single dataset evaluated (p. 1)"],
            }
        )
    )
    res = PaperSummarizer(LLMService(provider=mock_provider)).summarize(
        document_id=5, document_name="clinical_qa.pdf", pages=pages
    )
    md = format_summary_markdown(res)
    assert "### Overall Summary" in md
    assert "### Datasets" in md

    bm_id = db.add_bookmark(
        question=f"Paper Summary: {res.document_name}",
        answer=md,
        note="Saved Paper Summary",
        project_id=1,
    )
    saved = db.list_bookmarks(project_id=1, search_query="clinical_qa")
    assert len(saved) == 1
    assert saved[0]["id"] == bm_id
    assert saved[0]["note"] == "Saved Paper Summary"
    assert "86.4% accuracy achieved" in saved[0]["answer"]


def test_save_gap_analysis_persists_to_saved_research_db(tmp_path: Path):
    from core.research_gap_engine import ResearchGapResult, format_gap_analysis_markdown

    db = DatabaseManager(tmp_path / "gap_save.db")
    gap_res = ResearchGapResult(
        paper_names=["very_long_academic_filename_2024.pdf"],
        common_topics=["Sparse retrieval [very_long_academic_filename_2024.pdf, p. 1]"],
        frequent_methodologies=["BM25"],
        repeated_datasets_algorithms=["MS MARCO"],
        author_limitations=[
            {
                "paper": "very_long_academic_filename_2024.pdf",
                "page": "p. 8",
                "limitation": "Evaluated only on English corpora.",
            }
        ],
        potential_gaps=[
            {
                "gap_title": "Low-Resource Multilingual Evaluation",
                "why_underexplored": "Only English benchmarks were tested.",
                "supporting_evidence": "Single-language evaluation reported.",
                "citations": "[very_long_academic_filename_2024.pdf, p. 8]",
            }
        ],
        future_directions=["Benchmark cross-lingual retrieval [very_long_academic_filename_2024.pdf, p. 9]"],
        suggested_questions=["How does BM25 + dense RRF generalize to low-resource languages?"],
    )

    md = format_gap_analysis_markdown(gap_res)
    assert "### Potential Future Directions" in md
    assert "### Suggested Research Questions" in md
    assert "Low-Resource Multilingual Evaluation" in md

    bm_id = db.add_bookmark(
        question="Research Gap Analysis: very_long_academic_filename_2024.pdf",
        answer=md,
        note="Saved Research Gap Analysis",
        project_id=1,
    )
    saved = db.list_bookmarks(project_id=1, search_query="Multilingual")
    assert len(saved) == 1
    assert saved[0]["id"] == bm_id
    assert saved[0]["note"] == "Saved Research Gap Analysis"


def test_save_comparison_persists_to_saved_research_db(tmp_path: Path):
    from core.comparison_engine import ComparisonResult, format_comparison_markdown

    db = DatabaseManager(tmp_path / "comp_save.db")
    comp_res = ComparisonResult(
        paper_names=["paper_alpha_long_name.pdf", "paper_beta_long_name.pdf"],
        rows=[
            {
                "Dimension": "Methodologies",
                "paper_alpha_long_name.pdf": "Dense retrieval (p. 2)",
                "paper_beta_long_name.pdf": "BM25 + RRF (p. 3)",
            }
        ],
        similarities=["Both evaluate on MS MARCO [paper_alpha_long_name.pdf, p. 4]"],
        differences=["Dense vs hybrid retrieval [paper_beta_long_name.pdf, p. 3]"],
    )

    md = format_comparison_markdown(comp_res)
    assert "| Dimension | paper_alpha_long_name.pdf | paper_beta_long_name.pdf |" in md
    assert "### Key Similarities" in md
    assert "### Key Differences" in md

    bm_id = db.add_bookmark(
        question="Paper Comparison: paper_alpha_long_name.pdf, paper_beta_long_name.pdf",
        answer=md,
        note="Saved Paper Comparison",
        project_id=1,
    )
    saved = db.list_bookmarks(project_id=1, search_query="MS MARCO")
    assert len(saved) == 1
    assert saved[0]["id"] == bm_id
    assert saved[0]["note"] == "Saved Paper Comparison"


def test_summarizer_parses_fenced_json_with_unescaped_latex_and_truncated_json():
    pages = [
        PageText(
            page_number=1,
            text="Abstract\nTF-IDF weighting.\n1. Introduction\nDetails.\n2. Conclusion\nSummary.",
        )
    ]

    # 1. Fenced JSON containing single-backslash LaTeX (\text, \frac, \log, \alpha, \beta) & trailing commas
    noisy_fenced_response = (
        "Here is the structured summary:\n"
        "```json\n"
        "{\n"
        '  "paper_type": "conceptual",\n'
        '  "overall_summary": "Explains term weighting using $\\text{tf}(t,d)$ and $\\alpha + \\beta$ (p. 1).",\n'
        '  "section_summaries": {\n'
        '    "Pages 1-2": "Covers $\\log_{10}(\\frac{N}{\\text{df}(t)})$ formulation (p. 1).",\n'
        '  },\n'
        '  "contributions": ["Derives $\\text{idf}(t)$ weighting (p. 1)",],\n'
        '  "methodology": "Analytical derivation with $\\nabla f$ (p. 1).",\n'
        '  "datasets": "Not reported",\n'
        '  "key_findings": ["Sublinear scaling improves precision (p. 1)"],\n'
        '  "limitations": ["No empirical benchmark reported (p. 1)"],\n'
        "}\n"
        "```"
    )
    # Intentionally inject single-backslash LaTeX inside the JSON string (as LLMs often do)
    single_bs_response = noisy_fenced_response.replace("\\\\", "\\")

    res = PaperSummarizer(LLMService(provider=MockLLMProvider(single_bs_response))).summarize(
        document_id=1, document_name="tfidf.pdf", pages=pages
    )
    assert res.success is True
    assert not res.overall_summary.lstrip().startswith("{")
    assert "Explains term weighting" in res.overall_summary
    assert "Pages 1-2" in res.section_summaries
    assert len(res.contributions) == 1
    assert "Analytical derivation" in res.methodology
    assert res.datasets == "Not applicable (Conceptual / Review Paper)"
    assert len(res.key_findings) == 1
    assert len(res.limitations) == 1

    # 2. Truncated JSON (cut off mid-array at the end) still recovers all parsed fields
    truncated_response = (
        "```json\n"
        "{\n"
        '  "paper_type": "empirical",\n'
        '  "overall_summary": "Evaluates BM25 on MS MARCO (p. 1).",\n'
        '  "section_summaries": {"Abstract": "States retrieval goal (p. 1)."},\n'
        '  "contributions": ["BM25 tuning (p. 1)"],\n'
        '  "methodology": "Grid search over k1 and b (p. 1).",\n'
        '  "datasets": "MS MARCO (p. 1)",\n'
        '  "key_findings": ["MRR@10 improved by 4% (p. 1)"],\n'
        '  "limitations": ["Truncated item without closing bracket'
    )
    res_trunc = PaperSummarizer(LLMService(provider=MockLLMProvider(truncated_response))).summarize(
        document_id=2, document_name="bm25.pdf", pages=pages
    )
    assert res_trunc.success is True
    assert res_trunc.overall_summary == "Evaluates BM25 on MS MARCO (p. 1)."
    assert res_trunc.methodology == "Grid search over k1 and b (p. 1)."
    assert res_trunc.contributions == ["BM25 tuning (p. 1)"]
    assert res_trunc.key_findings == ["MRR@10 improved by 4% (p. 1)"]
    assert "Abstract" in res_trunc.section_summaries
