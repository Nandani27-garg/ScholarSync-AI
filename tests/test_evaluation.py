"""Tests for RAG evaluation metrics (Precision@K, Recall@K, Faithfulness, Citation Accuracy, Relevance)."""

from __future__ import annotations

from pathlib import Path

from core.evaluation_engine import (
    RAGEvaluationEngine,
    compute_precision_recall_at_k,
    compute_token_f1_relevance,
)
from core.rag_pipeline import RAGPipeline
from core.retrieval import SemanticRetriever
from core.text_chunker import TextChunker
from core.vector_store import VectorStore
from database.models import PageText, RetrievedChunk
from services.llm_service import LLMService
from tests.conftest import DeterministicTestEmbedder, MockLLMProvider


def test_precision_recall_and_f1_formulas():
    chunks = [
        RetrievedChunk("c1", 1, "paper_a.pdf", 1, 2, 0, "PubMedQA accuracy is 86.4%", 0.9),
        RetrievedChunk("c2", 2, "paper_b.pdf", 1, 5, 0, "Unrelated topic about compilers", 0.4),
        RetrievedChunk("c3", 1, "paper_a.pdf", 1, 3, 1, "Clinical limitations in English", 0.3),
    ]
    p_k, r_k, hits = compute_precision_recall_at_k(
        chunks,
        expected_doc_names=["paper_a.pdf"],
        expected_pages=[2],
        expected_keywords=["PubMedQA"],
        k=3,
    )
    assert hits == 1
    assert p_k == round(1 / 3, 4)
    assert r_k == 1.0

    f1 = compute_token_f1_relevance(
        "MediRAG achieved 86.4% accuracy on PubMedQA.",
        "MediRAG achieved 86.4% accuracy on PubMedQA benchmark.",
    )
    assert f1 > 0.85


def test_evaluation_engine_end_to_end(tmp_path: Path):
    embedder = DeterministicTestEmbedder()
    store = VectorStore(persist_dir=tmp_path / "eval_chroma", collection_name="eval_col")
    chunks = TextChunker().chunk_pages(
        [PageText(page_number=2, text="MediRAG achieved 86.4% accuracy on PubMedQA.")],
        document_id=1,
        document_name="paper_a.pdf",
        project_id=1,
    )
    store.add_chunks(chunks, embedder.embed_texts([c.text for c in chunks]))

    retriever = SemanticRetriever(embedding_manager=embedder, vector_store=store)
    mock_llm = LLMService(
        provider=MockLLMProvider(
            lambda p, s: "MediRAG achieved 86.4% accuracy on PubMedQA [paper_a.pdf, p. 2]."
        )
    )
    rag = RAGPipeline(retriever=retriever, llm_service=mock_llm)
    engine = RAGEvaluationEngine(retriever=retriever, rag_pipeline=rag)

    items = [
        {
            "question": "What accuracy did MediRAG achieve on PubMedQA?",
            "expected_documents": ["paper_a.pdf"],
            "expected_pages": [2],
            "expected_keywords": ["86.4%"],
            "reference_answer": "MediRAG achieved 86.4% accuracy on PubMedQA.",
        }
    ]
    res = engine.evaluate(items, top_k=3, evaluate_answers=True)
    assert res.precision_at_k == 1.0
    assert res.recall_at_k == 1.0
    assert res.citation_accuracy == 1.0
    assert res.faithfulness_score == 1.0
    assert res.answer_relevance is not None and res.answer_relevance > 0.8


def test_math_formula_faithfulness_and_latency_chart_bounds(tmp_path: Path):
    from components.charts import build_latency_chart

    embedder = DeterministicTestEmbedder()
    store = VectorStore(persist_dir=tmp_path / "math_eval_chroma", collection_name="math_eval_col")
    chunks = TextChunker().chunk_pages(
        [
            PageText(
                page_number=4,
                text=(
                    "Precision_k measures the fraction of relevant documents in the top k retrieved results, "
                    "calculated as relevant items in top k divided by k."
                ),
            )
        ],
        document_id=1,
        document_name="ir_metrics.pdf",
        project_id=1,
    )
    store.add_chunks(chunks, embedder.embed_texts([c.text for c in chunks]))

    retriever = SemanticRetriever(embedding_manager=embedder, vector_store=store)
    latex_answer = (
        r"$\text{Precision}_k$ measures the fraction of relevant documents in the top $k$ retrieved results: "
        r"$$\text{Precision}_k = \frac{\text{relevant items in top } k}{k}$$ [ir_metrics.pdf, p. 4]."
    )
    mock_llm = LLMService(provider=MockLLMProvider(lambda p, s: latex_answer))
    rag = RAGPipeline(retriever=retriever, llm_service=mock_llm)
    engine = RAGEvaluationEngine(retriever=retriever, rag_pipeline=rag)

    items = [
        {
            "question": "How is Precision_k defined?",
            "expected_documents": ["ir_metrics.pdf"],
            "expected_pages": [4],
            "expected_keywords": ["Precision_k"],
            "reference_answer": "Precision_k is relevant items in top k divided by k.",
        }
    ]
    res = engine.evaluate(items, top_k=3, evaluate_answers=True)
    assert res.citation_accuracy == 1.0
    assert res.faithfulness_score == 1.0
    assert res.answer_relevance is not None and res.answer_relevance >= 0.5

    fig = build_latency_chart(res.item_results)
    assert fig.layout.title.text == "Query Latency & Precision@K"
    assert fig.layout.coloraxis.cmin == 0
    assert fig.layout.coloraxis.cmax == 1
