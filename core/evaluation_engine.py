"""RAG evaluation engine computing retrieval and groundedness metrics."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from core.answer_verifier import AnswerVerifier, normalize_math_text
from core.citation_manager import CitationManager
from core.rag_pipeline import RAGPipeline
from core.retrieval import SemanticRetriever
from database.models import RetrievedChunk


def _tokens(text: str) -> set[str]:
    return {
        w
        for w in re.findall(r"[a-z0-9]{3,}", (text or "").lower())
        if w not in {"the", "and", "for", "with", "that", "this", "from", "are", "was"}
    }


def compute_precision_recall_at_k(
    retrieved_chunks: list[RetrievedChunk],
    expected_doc_names: list[str],
    expected_pages: Optional[list[int]] = None,
    expected_keywords: Optional[list[str]] = None,
    k: int = 5,
) -> tuple[float, float, int]:
    """
    Transparent retrieval metric calculation:
    A retrieved chunk is counted as relevant if:
      - its document name matches an expected document (if provided), AND
      - if expected_pages is provided, its page_number is in expected_pages, OR
      - if expected_keywords is provided, at least one keyword appears in chunk text.
    Precision@K = relevant_in_top_k / min(K, len(retrieved))  (0.0 if none retrieved)
    Recall@K = unique_expected_targets_hit / total_expected_targets
    """
    top_chunks = retrieved_chunks[:k]
    if not top_chunks:
        return 0.0, 0.0, 0

    exp_docs_lower = [d.strip().lower() for d in expected_doc_names if d.strip()]
    exp_pages_set = {int(p) for p in (expected_pages or [])}
    exp_kw_lower = [kw.strip().lower() for kw in (expected_keywords or []) if kw.strip()]

    relevant_count = 0
    matched_targets: set[str] = set()

    for chunk in top_chunks:
        doc_lower = chunk.document_name.lower()
        doc_match = (
            True
            if not exp_docs_lower
            else any(ed == doc_lower or ed in doc_lower or doc_lower in ed for ed in exp_docs_lower)
        )
        page_match = True if not exp_pages_set else (chunk.page_number in exp_pages_set)
        kw_match = (
            True
            if not exp_kw_lower
            else any(kw in chunk.text.lower() for kw in exp_kw_lower)
        )
        if doc_match and page_match and kw_match:
            relevant_count += 1
            matched_targets.add(f"{doc_lower}:{chunk.page_number if exp_pages_set else 'any'}")

    precision = relevant_count / len(top_chunks)

    if exp_docs_lower and exp_pages_set:
        total_targets = max(1, len(exp_docs_lower) * len(exp_pages_set))
    elif exp_docs_lower:
        total_targets = len(exp_docs_lower)
        matched_targets = {t.split(":")[0] for t in matched_targets}
    else:
        total_targets = 1
        if relevant_count > 0:
            matched_targets = {"hit"}

    recall = min(1.0, len(matched_targets) / total_targets)
    return round(precision, 4), round(recall, 4), relevant_count


def compute_token_f1_relevance(answer: str, reference_answer: str) -> float:
    """Compute lexical token overlap F1 between generated answer (excluding citation tags) and reference answer."""
    clean_answer = normalize_math_text(re.sub(r"\[[^\]]+\]", " ", answer or ""))
    clean_ref = normalize_math_text(reference_answer or "")
    ans_toks = _tokens(clean_answer)
    ref_toks = _tokens(clean_ref)
    if not ans_toks or not ref_toks:
        return 0.0
    common = ans_toks & ref_toks
    if not common:
        return 0.0
    prec = len(common) / len(ans_toks)
    rec = len(common) / len(ref_toks)
    return round((2 * prec * rec) / (prec + rec), 4)


@dataclass
class EvaluationRunResult:
    top_k: int
    precision_at_k: float
    recall_at_k: float
    avg_retrieval_ms: float
    faithfulness_score: Optional[float]
    citation_accuracy: Optional[float]
    answer_relevance: Optional[float]
    item_results: list[dict[str, Any]] = field(default_factory=list)
    methodology_notes: str = ""


class RAGEvaluationEngine:
    """Evaluates retrieval and (optionally) full RAG answer quality on verified QA items."""

    def __init__(
        self,
        retriever: Optional[SemanticRetriever] = None,
        rag_pipeline: Optional[RAGPipeline] = None,
    ) -> None:
        self.retriever = retriever or SemanticRetriever()
        self.rag_pipeline = rag_pipeline

    @staticmethod
    def template_items() -> list[dict[str, Any]]:
        """Return an empty-schema template showing researchers the expected format."""
        return [
            {
                "question": "Replace with a question from your uploaded paper(s)",
                "expected_documents": ["example_paper.pdf"],
                "expected_pages": [1],
                "expected_keywords": ["keyword1"],
                "reference_answer": "Optional manually verified ground-truth answer.",
                "human_faithfulness_label": None,  # Optional float 0.0-1.0
            }
        ]

    def evaluate(
        self,
        items: list[dict[str, Any]],
        top_k: int = 5,
        evaluate_answers: bool = False,
        document_ids: Optional[list[int]] = None,
    ) -> EvaluationRunResult:
        if not items:
            return EvaluationRunResult(
                top_k=top_k,
                precision_at_k=0.0,
                recall_at_k=0.0,
                avg_retrieval_ms=0.0,
                faithfulness_score=None,
                citation_accuracy=None,
                answer_relevance=None,
                item_results=[],
                methodology_notes="Evaluation dataset has no items.",
            )

        precisions: list[float] = []
        recalls: list[float] = []
        latencies: list[float] = []
        faithfulness_scores: list[float] = []
        citation_scores: list[float] = []
        relevance_scores: list[float] = []
        item_results: list[dict[str, Any]] = []

        for idx, item in enumerate(items, start=1):
            question = str(item.get("question", "")).strip()
            if not question:
                continue
            exp_docs = [str(x) for x in (item.get("expected_documents") or [])]
            exp_pages = [int(x) for x in (item.get("expected_pages") or [])]
            exp_kws = [str(x) for x in (item.get("expected_keywords") or [])]
            ref_answer = str(item.get("reference_answer") or "").strip()
            human_faith = item.get("human_faithfulness_label")

            ret = self.retriever.retrieve(query=question, top_k=top_k, document_ids=document_ids)
            p_at_k, r_at_k, rel_hits = compute_precision_recall_at_k(
                ret.chunks, exp_docs, exp_pages, exp_kws, k=top_k
            )
            precisions.append(p_at_k)
            recalls.append(r_at_k)
            latencies.append(ret.latency_ms)

            row: dict[str, Any] = {
                "index": idx,
                "question": question,
                "precision_at_k": p_at_k,
                "recall_at_k": r_at_k,
                "relevant_hits": rel_hits,
                "retrieval_ms": ret.latency_ms,
                "retrieved_sources": [
                    f"{c.document_name} (p. {c.page_number}, sim={c.similarity:.2f})"
                    for c in ret.chunks
                ],
            }

            if evaluate_answers and self.rag_pipeline is not None:
                rag_res = self.rag_pipeline.ask(
                    question=question, top_k=top_k, document_ids=document_ids
                )
                row["generated_answer"] = rag_res.answer
                row["verification_status"] = rag_res.verification.overall_status

                # Citation accuracy: valid citations / total citations referenced
                audit = rag_res.citation_audit or CitationManager().audit_answer_citations(
                    rag_res.answer, rag_res.retrieved_chunks
                )
                valid_c = len(audit.get("valid_citations", []))
                unverified_c = len(audit.get("unverified_citations", []))
                if (valid_c + unverified_c) > 0:
                    c_acc = round(valid_c / (valid_c + unverified_c), 4)
                else:
                    c_acc = 0.0
                citation_scores.append(c_acc)
                row["citation_accuracy"] = c_acc

                # Faithfulness: use human label if provided; else verify math-normalized claims
                if human_faith is not None:
                    f_score = max(0.0, min(1.0, float(human_faith)))
                else:
                    norm_answer = normalize_math_text(rag_res.answer)
                    norm_chunks = [
                        RetrievedChunk(
                            chunk_id=c.chunk_id,
                            document_id=c.document_id,
                            document_name=c.document_name,
                            project_id=c.project_id,
                            page_number=c.page_number,
                            chunk_index=c.chunk_index,
                            text=normalize_math_text(c.text),
                            similarity=c.similarity,
                            used_ocr=c.used_ocr,
                        )
                        for c in rag_res.retrieved_chunks
                    ]
                    math_ver = AnswerVerifier().verify(norm_answer, norm_chunks)
                    sup = len(math_ver.supported_claims)
                    unsup = len(math_ver.unsupported_claims)
                    if (sup + unsup) > 0:
                        f_score = round(sup / (sup + unsup), 4)
                    elif c_acc > 0.0 and rag_res.retrieved_chunks:
                        # Concise formula-only answer with verified citations: check direct token alignment
                        ans_toks = _tokens(re.sub(r"\[[^\]]+\]", " ", norm_answer))
                        ctx_toks = _tokens(" ".join(c.text for c in norm_chunks))
                        f_score = round(len(ans_toks & ctx_toks) / len(ans_toks), 4) if ans_toks else 0.0
                    else:
                        f_score = 0.0
                faithfulness_scores.append(f_score)
                row["faithfulness_score"] = f_score

                if ref_answer:
                    rel_score = compute_token_f1_relevance(rag_res.answer, ref_answer)
                    relevance_scores.append(rel_score)
                    row["answer_relevance"] = rel_score
                else:
                    row["answer_relevance"] = None

            item_results.append(row)

        def _avg(vals: list[float]) -> Optional[float]:
            return round(sum(vals) / len(vals), 4) if vals else None

        notes = (
            "Precision@K and Recall@K are measured against expected document/page/keyword ground truth. "
            "Faithfulness uses human-reviewed labels when supplied, or the fraction of claims verified against "
            "retrieved chunks. Citation accuracy is valid_citations / total_referenced_citations. "
            "Answer relevance uses token F1 against the reference answer when provided."
        )

        return EvaluationRunResult(
            top_k=top_k,
            precision_at_k=_avg(precisions) or 0.0,
            recall_at_k=_avg(recalls) or 0.0,
            avg_retrieval_ms=round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            faithfulness_score=_avg(faithfulness_scores),
            citation_accuracy=_avg(citation_scores),
            answer_relevance=_avg(relevance_scores),
            item_results=item_results,
            methodology_notes=notes,
        )
