"""Chat session, history, bookmarking, and saved-passage service."""

from __future__ import annotations

from typing import Any, Optional

from core.rag_pipeline import RAGAnswer, RAGPipeline
from database.db_manager import DatabaseManager


class ChatService:
    """Manages conversational RAG sessions and research bookmarks in SQLite."""

    def __init__(self, db: DatabaseManager, rag_pipeline: RAGPipeline) -> None:
        self.db = db
        self.rag = rag_pipeline

    def ensure_session(
        self,
        session_id: Optional[int],
        title: str = "New Research Chat",
        project_id: Optional[int] = None,
        selected_doc_ids: Optional[list[int]] = None,
    ) -> int:
        if session_id is not None:
            existing = self.db.get_chat_session(session_id)
            if existing:
                return session_id
        return self.db.create_chat_session(
            title=title,
            project_id=project_id,
            selected_doc_ids=selected_doc_ids or [],
        )

    def send_message(
        self,
        session_id: int,
        question: str,
        top_k: int = 5,
        document_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
        retrieval_mode: str = "hybrid",
        use_reranker: Optional[bool] = None,
    ) -> tuple[int, RAGAnswer]:
        history = self.db.get_chat_messages(session_id)
        # Update session title from first question if still generic
        sess = self.db.get_chat_session(session_id)
        if sess and (sess["title"] in {"New Research Chat", "New Research Session"} or not history):
            auto_title = question.strip()[:60] + ("..." if len(question.strip()) > 60 else "")
            self.db.update_chat_session(session_id, title=auto_title, selected_doc_ids=document_ids)
        elif document_ids is not None:
            self.db.update_chat_session(session_id, selected_doc_ids=document_ids)

        self.db.add_chat_message(session_id=session_id, role="user", content=question)

        rag_answer = self.rag.ask(
            question=question,
            top_k=top_k,
            document_ids=document_ids,
            project_id=project_id,
            chat_history=history,
            retrieval_mode=retrieval_mode,
            use_reranker=use_reranker,
        )

        citations_dicts = self.rag.serialize_citations(rag_answer.citations)
        chunks_dicts = self.rag.serialize_chunks(rag_answer.retrieved_chunks)
        verification_dict = self.rag.verifier.to_dict(rag_answer.verification)

        assistant_msg_id = self.db.add_chat_message(
            session_id=session_id,
            role="assistant",
            content=rag_answer.answer,
            citations=citations_dicts,
            verification=verification_dict,
            retrieved_chunks=chunks_dicts,
        )
        return assistant_msg_id, rag_answer

    def bookmark_answer(
        self,
        answer: str,
        question: str = "",
        citations: Optional[list[dict[str, Any]]] = None,
        note: str = "",
        project_id: Optional[int] = None,
        session_id: Optional[int] = None,
        message_id: Optional[int] = None,
    ) -> int:
        return self.db.add_bookmark(
            answer=answer,
            question=question,
            citations=citations,
            note=note,
            project_id=project_id,
            session_id=session_id,
            message_id=message_id,
        )

    def save_passage(
        self,
        document_id: Optional[int],
        document_name: str,
        page_number: int,
        passage_text: str,
        note: str = "",
        project_id: Optional[int] = None,
    ) -> int:
        return self.db.add_saved_passage(
            document_id=document_id,
            document_name=document_name,
            page_number=page_number,
            passage_text=passage_text,
            note=note,
            project_id=project_id,
        )
