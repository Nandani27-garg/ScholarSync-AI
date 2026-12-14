"""End-to-end RAG question-answering pipeline with strict grounding and citations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from config import STRICT_RAG_SYSTEM_PROMPT, get_config
from core.answer_verifier import AnswerVerifier
from core.citation_manager import CitationManager
from core.retrieval import SemanticRetriever
from database.db_manager import DatabaseManager
from database.models import Citation, RetrievedChunk, VerificationReport
from services.llm_service import LLMService


@dataclass
class RAGAnswer:
    question: str
    answer: str
    retrieved_chunks: list[RetrievedChunk] = field(default_factory=list)
    citations: list[Citation] = field(default_factory=list)
    citation_audit: dict[str, Any] = field(default_factory=dict)
    verification: VerificationReport = field(
        default_factory=lambda: VerificationReport(overall_status="Insufficient Evidence")
    )
    retrieval_latency_ms: float = 0.0
    llm_success: bool = True
    error_message: str = ""


class RAGPipeline:
    """Orchestrates semantic retrieval, grounded LLM generation, citations, and verification."""

    def __init__(
        self,
        retriever: Optional[SemanticRetriever] = None,
        llm_service: Optional[LLMService] = None,
        citation_manager: Optional[CitationManager] = None,
        verifier: Optional[AnswerVerifier] = None,
        db: Optional[DatabaseManager] = None,
    ) -> None:
        self.db = db
        self.retriever = retriever or SemanticRetriever()
        self.llm = llm_service or LLMService()
        self.citation_manager = citation_manager or CitationManager(db=db)
        self.verifier = verifier or AnswerVerifier(citation_manager=self.citation_manager)

    @staticmethod
    def _format_context(chunks: list[RetrievedChunk]) -> str:
        blocks = []
        for idx, c in enumerate(chunks, start=1):
            blocks.append(
                f"[Passage {idx} | Document: {c.document_name} | Page: {c.page_number} | "
                f"Chunk ID: {c.chunk_id} | Similarity: {c.similarity:.3f}]\n{c.text}"
            )
        return "\n\n---\n\n".join(blocks)

    @staticmethod
    def _format_history(history: Optional[list[dict[str, Any]]], max_turns: int = 6) -> str:
        if not history:
            return "No prior conversation history."
        recent = history[-max_turns:]
        lines = []
        for msg in recent:
            role = "Researcher" if msg.get("role") == "user" else "ScholarSync AI"
            lines.append(f"{role}: {msg.get('content', '').strip()}")
        return "\n".join(lines)

    def ask(
        self,
        question: str,
        top_k: Optional[int] = None,
        document_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
        chat_history: Optional[list[dict[str, Any]]] = None,
        min_similarity: float = 0.12,
        retrieval_mode: str = "hybrid",
    ) -> RAGAnswer:
        cfg = get_config()
        k = top_k if top_k is not None else cfg.default_top_k

        retrieval = self.retriever.retrieve(
            query=question,
            top_k=k,
            document_ids=document_ids,
            project_id=project_id,
            min_similarity=min_similarity,
            mode=retrieval_mode,
        )

        if not retrieval.chunks:
            msg = (
                "The answer cannot be established from the uploaded documents because no relevant "
                "passages were retrieved for your query in the selected scope. Try selecting more "
                "documents, lowering the similarity threshold, or rephrasing your question."
            )
            return RAGAnswer(
                question=question,
                answer=msg,
                retrieved_chunks=[],
                citations=[],
                citation_audit={"referenced_count": 0, "valid_citations": [], "unverified_citations": []},
                verification=VerificationReport(
                    overall_status="Insufficient Evidence",
                    summary="No relevant passages retrieved from the selected documents.",
                ),
                retrieval_latency_ms=retrieval.latency_ms,
                llm_success=True,
            )

        context_str = self._format_context(retrieval.chunks)
        history_str = self._format_history(chat_history)

        prompt = (
            f"CONVERSATION HISTORY:\n{history_str}\n\n"
            f"RETRIEVED RESEARCH CONTEXT:\n{context_str}\n\n"
            f"RESEARCHER QUESTION:\n{question}\n\n"
            "INSTRUCTIONS:\n"
            "1. Answer strictly using the RETRIEVED RESEARCH CONTEXT above.\n"
            "2. Attach inline citations in the exact format [DocumentName, p. PageNumber] after claims.\n"
            "3. If the context does not contain enough evidence to answer part or all of the question, "
            "explicitly state that it cannot be established from the uploaded documents.\n"
            "4. If different papers report differing values or conclusions, point out both with their respective citations."
        )

        llm_resp = self.llm.generate(
            prompt=prompt,
            system_prompt=STRICT_RAG_SYSTEM_PROMPT,
            temperature=0.15,
            max_tokens=2048,
        )

        citations = self.citation_manager.build_citations(retrieval.chunks)

        if not llm_resp.success:
            fallback_msg = (
                f"Unable to generate an AI response right now ({llm_resp.error_message}). "
                "However, the most relevant source passages retrieved from your documents are shown below."
            )
            return RAGAnswer(
                question=question,
                answer=fallback_msg,
                retrieved_chunks=retrieval.chunks,
                citations=citations,
                citation_audit={"referenced_count": 0, "valid_citations": [], "unverified_citations": []},
                verification=VerificationReport(
                    overall_status="Insufficient Evidence",
                    summary="LLM generation unavailable; showing raw retrieved evidence only.",
                ),
                retrieval_latency_ms=retrieval.latency_ms,
                llm_success=False,
                error_message=llm_resp.error_message,
            )

        audit = self.citation_manager.audit_answer_citations(llm_resp.text, retrieval.chunks)
        verification = self.verifier.verify(llm_resp.text, retrieval.chunks)

        return RAGAnswer(
            question=question,
            answer=llm_resp.text,
            retrieved_chunks=retrieval.chunks,
            citations=citations,
            citation_audit=audit,
            verification=verification,
            retrieval_latency_ms=retrieval.latency_ms,
            llm_success=True,
        )

    @staticmethod
    def serialize_chunks(chunks: list[RetrievedChunk]) -> list[dict[str, Any]]:
        return [asdict(c) for c in chunks]

    @staticmethod
    def serialize_citations(citations: list[Citation]) -> list[dict[str, Any]]:
        return [asdict(c) for c in citations]
