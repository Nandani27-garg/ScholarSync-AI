"""End-to-end tests for RAG pipeline, summarizer, comparison, gap engine, chat persistence, and exports."""

from __future__ import annotations

import json
from pathlib import Path

from core.comparison_engine import ComparisonEngine
from core.pdf_processor import PDFProcessor
from core.rag_pipeline import RAGPipeline
from core.research_gap_engine import COLLECTION_SCOPE_DISCLAIMER, ResearchGapEngine
from core.retrieval import SemanticRetriever
from core.summarizer import PaperSummarizer
from core.vector_store import VectorStore
from database.db_manager import DatabaseManager
from services.chat_service import ChatService
from services.document_service import DocumentService
from services.export_service import ExportService
from services.llm_service import LLMService
from services.report_service import ReportService
from tests.conftest import DeterministicTestEmbedder, MockLLMProvider


def _setup_indexed_workspace(tmp_path: Path, sample_pdfs: list[Path]):
    from config import AppConfig

    cfg = AppConfig(
        data_dir=tmp_path / "data",
        uploads_dir=tmp_path / "data" / "uploads",
        processed_dir=tmp_path / "data" / "processed",
        chroma_dir=tmp_path / "data" / "chroma",
        exports_dir=tmp_path / "data" / "exports",
        evaluations_dir=tmp_path / "data" / "evaluations",
        db_path=tmp_path / "data" / "app.db",
    )
    db = DatabaseManager(cfg.db_path)
    embedder = DeterministicTestEmbedder()
    store = VectorStore(persist_dir=cfg.chroma_dir, collection_name="e2e_col")
    doc_svc = DocumentService(db=db, config=cfg, embedding_manager=embedder, vector_store=store)
    for pdf in sample_pdfs:
        res = doc_svc.ingest_pdf_bytes(pdf.name, pdf.read_bytes(), project_id=1)
        assert res["status"] == "indexed"
    retriever = SemanticRetriever(embedding_manager=embedder, vector_store=store)
    return cfg, db, doc_svc, retriever


def test_rag_pipeline_and_chat_persistence(tmp_path: Path, sample_research_pdfs: list[Path]):
    _, db, _, retriever = _setup_indexed_workspace(tmp_path, sample_research_pdfs)
    mock_provider = MockLLMProvider(
        lambda prompt, sys: "MediRAG achieved 86.4% accuracy on PubMedQA [rag_healthcare_2024.pdf, p. 2]."
    )
    llm_svc = LLMService(provider=mock_provider)
    pipeline = RAGPipeline(retriever=retriever, llm_service=llm_svc, db=db)
    chat_svc = ChatService(db=db, rag_pipeline=pipeline)

    sess_id = chat_svc.ensure_session(None, project_id=1)
    msg_id, ans = chat_svc.send_message(sess_id, "What accuracy did MediRAG achieve on PubMedQA?", top_k=3)

    assert ans.llm_success is True
    assert "86.4%" in ans.answer
    assert len(ans.citations) >= 1
    assert any(c.document_name == "rag_healthcare_2024.pdf" for c in ans.citations)

    # Persistence check
    msgs = db.get_chat_messages(sess_id)
    assert len(msgs) == 2
    assert msgs[1]["id"] == msg_id

    bm_id = chat_svc.bookmark_answer(ans.answer, question=ans.question, citations=msgs[1]["citations"])
    assert len(db.list_bookmarks()) == 1
    db.delete_bookmark(bm_id)
    assert len(db.list_bookmarks()) == 0


def test_summarizer_comparison_gap_and_exports(tmp_path: Path, sample_research_pdfs: list[Path]):
    _, db, _, _ = _setup_indexed_workspace(tmp_path, sample_research_pdfs)
    docs = db.list_documents(status="indexed")
    assert len(docs) == 2

    # 1. Summarizer
    sum_provider = MockLLMProvider(
        json.dumps(
            {
                "overall_summary": "MediRAG grounds clinical QA on PubMedQA (p. 1-2).",
                "section_summaries": {"Abstract": "Introduces MediRAG (p. 1)."},
                "contributions": ["Clinical RAG pipeline (p. 1)"],
                "methodology": "1000-char chunking with ChromaDB (p. 2).",
                "datasets": "PubMedQA (p. 1)",
                "key_findings": ["86.4% accuracy on PubMedQA (p. 2)"],
                "limitations": ["Reliance on English guidelines (p. 2)"],
            }
        )
    )
    summarizer = PaperSummarizer(LLMService(provider=sum_provider))
    sum_res = summarizer.summarize(
        document_id=docs[0]["id"],
        document_name=docs[0]["original_filename"],
        extracted_text_path=docs[0]["extracted_text_path"],
    )
    assert sum_res.success is True
    assert "MediRAG" in sum_res.overall_summary

    # 2. Cross-paper Comparison
    comp_payload = {
        "papers": {
            docs[0]["original_filename"]: {
                "objectives": "Clinical QA (p. 1)",
                "methodologies": "Dense RAG (p. 2)",
                "algorithms": "MediRAG (p. 1)",
                "datasets": "PubMedQA (p. 1)",
                "evaluation_metrics": "Accuracy (p. 2)",
                "reported_performance": "86.4% (p. 2)",
                "key_findings": "Reduces hallucination (p. 1)",
                "limitations": "English only (p. 2)",
                "future_directions": "Not reported",
            },
            docs[1]["original_filename"]: {
                "objectives": "Scientific hybrid search (p. 1)",
                "methodologies": "BM25 + MiniLM (p. 1)",
                "algorithms": "HybridBM25 (p. 1)",
                "datasets": "PubMedQA (p. 2)",
                "evaluation_metrics": "Accuracy, Recall@5 (p. 2)",
                "reported_performance": "79.2%, 0.81 Recall@5 (p. 2)",
                "key_findings": "Improves paraphrase matching (p. 1)",
                "limitations": "Not reported",
                "future_directions": "Multilingual & scanned notes (p. 2)",
            },
        },
        "similarities": ["Both evaluate on PubMedQA"],
        "differences": ["Dense-only vs hybrid BM25+MiniLM retrieval"],
    }
    comp_engine = ComparisonEngine(LLMService(provider=MockLLMProvider(json.dumps(comp_payload))))
    comp_res = comp_engine.compare(docs)
    assert comp_res.success is True
    assert len(comp_res.rows) == 9

    # 3. Research Gap Engine
    gap_payload = {
        "common_topics": ["Biomedical retrieval [rag_healthcare_2024.pdf, p. 1]"],
        "frequent_methodologies": ["Dense embeddings"],
        "repeated_datasets_algorithms": ["PubMedQA"],
        "author_limitations": [{"paper": "rag_healthcare_2024.pdf", "page": "p. 2", "limitation": "English guidelines only"}],
        "potential_gaps": [
            {
                "gap_title": "Multilingual Scanned Clinical Notes",
                "why_underexplored": "Only English digital text was evaluated.",
                "supporting_evidence": "Both papers focus on English PubMedQA.",
                "citations": "[rag_healthcare_2024.pdf, p. 2], [hybrid_search_2023.pdf, p. 2]",
            }
        ],
        "future_directions": ["Evaluate OCR + multilingual retrieval"],
        "suggested_questions": ["How does OCR noise affect hybrid retrieval accuracy?"],
    }
    gap_engine = ResearchGapEngine(LLMService(provider=MockLLMProvider(json.dumps(gap_payload))))
    gap_res = gap_engine.analyze(docs)
    assert gap_res.success is True
    assert gap_res.disclaimer == COLLECTION_SCOPE_DISCLAIMER
    assert len(gap_res.potential_gaps) == 1

    # 4. Reports & Exports (PDF, DOCX, CSV)
    rep_svc = ReportService()
    comp_report = rep_svc.build_comparison_report("Test Project", docs, comp_res)
    pdf_bytes = ExportService.to_pdf_bytes(comp_report)
    docx_bytes = ExportService.to_docx_bytes(comp_report)
    csv_bytes = ExportService.comparison_rows_to_csv_bytes(comp_res.rows)

    assert pdf_bytes.startswith(b"%PDF")
    assert len(docx_bytes) > 500
    assert b"Dimension" in csv_bytes


def test_default_local_model_and_llm_failure_fallback(tmp_path: Path, sample_research_pdfs: list[Path], monkeypatch):
    monkeypatch.delenv("LOCAL_LLM_MODEL", raising=False)
    from config import AppConfig, INSUFFICIENT_EVIDENCE_MESSAGE
    from pages.research_chat import _serialize_citations, _serialize_verification
    from services.llm_service import LLMResponse, LocalLoRAProvider

    cfg = AppConfig()
    assert cfg.local_llm_model == "Qwen/Qwen2.5-0.5B-Instruct"
    assert LocalLoRAProvider().base_model == "Qwen/Qwen2.5-0.5B-Instruct"
    info = LLMService(config=cfg).get_provider_info()
    assert info["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert info["provider"] in {"local_lora", "local_base"}

    _, db, _, retriever = _setup_indexed_workspace(tmp_path, sample_research_pdfs)

    # Empty retrieval returns canonical abstention message
    rag_ok = RAGPipeline(retriever=retriever, llm_service=LLMService(provider=MockLLMProvider("Unused")), db=db)
    empty_ans = rag_ok.ask("xyzzyqv unrelated quantum banana moonbase", min_similarity=0.99, retrieval_mode="dense")
    assert empty_ans.answer == INSUFFICIENT_EVIDENCE_MESSAGE
    assert empty_ans.verification.overall_status == "Insufficient Evidence"

    class FailingProvider:
        def generate(self, prompt: str, system_prompt: str = "", temperature: float = 0.2, max_tokens: int = 2048):
            return LLMResponse(
                text="",
                model="Qwen/Qwen2.5-0.5B-Instruct",
                provider="local_lora",
                success=False,
                error_type="local_inference_error",
                error_message="Simulated local model failure",
            )

    rag = RAGPipeline(retriever=retriever, llm_service=LLMService(provider=FailingProvider()), db=db)
    chat_svc = ChatService(db=db, rag_pipeline=rag)
    sess_id = chat_svc.ensure_session(None, project_id=1)

    _, rag_ans = chat_svc.send_message(sess_id, "What accuracy did MediRAG achieve on PubMedQA?", top_k=3)
    assert rag_ans.llm_success is False
    assert "Unable to generate an AI response" in rag_ans.answer
    assert len(rag_ans.retrieved_chunks) >= 1
    assert len(rag_ans.citations) >= 1

    ver_dict = _serialize_verification(getattr(rag_ans, "verification", None))
    assert ver_dict["overall_status"] == "Insufficient Evidence"
    assert _serialize_verification({"overall_status": "Supported"}) == {"overall_status": "Supported"}
    assert _serialize_verification(None) == {}

    cite_dicts = _serialize_citations(getattr(rag_ans, "citations", None))
    assert len(cite_dicts) == len(rag_ans.citations)
    assert cite_dicts[0]["document_name"]

