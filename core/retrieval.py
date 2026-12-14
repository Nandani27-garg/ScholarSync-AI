"""Hybrid retrieval module combining BM25 lexical search and ChromaDB dense embeddings via RRF."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Optional

from rank_bm25 import BM25Okapi

from core.embedding_manager import EmbeddingManager
from core.vector_store import VectorStore
from database.models import RetrievedChunk


def tokenize_for_bm25(text: str) -> list[str]:
    """
    Tokenize text for BM25 while preserving technical acronyms, numbers, and compound tokens
    (e.g., 'tf-idf' emits ['tf-idf', 'tf', 'idf'], 'BM25' emits ['bm25']).
    """
    raw_terms = re.findall(r"[A-Za-z0-9]+(?:[._/\-][A-Za-z0-9]+)*", (text or "").lower())
    tokens: list[str] = []
    for term in raw_terms:
        tokens.append(term)
        if any(sep in term for sep in ("-", "_", ".", "/")):
            parts = [p for p in re.split(r"[-_./]+", term) if p]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    latency_ms: float
    retrieval_mode: str = "hybrid"


class SemanticRetriever:
    """Retrieves top-K chunks using Hybrid BM25 + Dense Vector Search fused via Reciprocal Rank Fusion."""

    def __init__(
        self,
        embedding_manager: Optional[EmbeddingManager] = None,
        vector_store: Optional[VectorStore] = None,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
    ) -> None:
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.vector_store = vector_store or VectorStore()
        self.rrf_k = max(1, int(rrf_k))
        self.dense_weight = float(dense_weight)
        self.bm25_weight = float(bm25_weight)

    def _bm25_rank(
        self,
        query: str,
        corpus_chunks: list[RetrievedChunk],
    ) -> list[tuple[RetrievedChunk, float]]:
        if not corpus_chunks:
            return []
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []
        q_set = set(query_tokens)
        tokenized_docs = [tokenize_for_bm25(c.text) for c in corpus_chunks]
        bm25 = BM25Okapi(tokenized_docs)
        scores = bm25.get_scores(query_tokens)
        scored: list[tuple[RetrievedChunk, float]] = []
        for chunk, doc_toks, score in zip(corpus_chunks, tokenized_docs, scores):
            s_val = float(score)
            if s_val > 0.0:
                scored.append((chunk, s_val))
            else:
                # On small corpora (e.g., 1-2 chunks), BM25Okapi IDF can clamp to <= 0 even on exact matches
                overlap = q_set & set(doc_toks)
                if overlap:
                    scored.append((chunk, len(overlap) / len(q_set)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
        min_similarity: float = 0.0,
        mode: str = "hybrid",
    ) -> RetrievalResult:
        cleaned = (query or "").strip()
        if not cleaned:
            return RetrievalResult(query="", chunks=[], latency_ms=0.0, retrieval_mode=mode)

        t0 = time.perf_counter()
        query_emb = self.embedding_manager.embed_query(cleaned)

        if mode == "dense":
            chunks = self.vector_store.query(
                query_embedding=query_emb,
                top_k=top_k,
                document_ids=document_ids,
                project_id=project_id,
            )
            if min_similarity > 0.0:
                chunks = [c for c in chunks if c.similarity >= min_similarity]
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return RetrievalResult(query=cleaned, chunks=chunks, latency_ms=elapsed_ms, retrieval_mode="dense")

        # Hybrid Retrieval: Dense Vector Search + BM25 fused via Reciprocal Rank Fusion (RRF)
        candidate_k = max(top_k * 4, 20)
        dense_chunks = self.vector_store.query(
            query_embedding=query_emb,
            top_k=candidate_k,
            document_ids=document_ids,
            project_id=project_id,
        )
        scoped_chunks = self.vector_store.get_chunks(
            document_ids=document_ids,
            project_id=project_id,
        )
        bm25_ranked = self._bm25_rank(cleaned, scoped_chunks)

        chunk_by_id: dict[str, RetrievedChunk] = {}
        dense_sim_map: dict[str, float] = {}
        dense_rank_map: dict[str, int] = {}
        for rank, c in enumerate(dense_chunks, start=1):
            chunk_by_id[c.chunk_id] = c
            dense_sim_map[c.chunk_id] = c.similarity
            dense_rank_map[c.chunk_id] = rank

        bm25_rank_map: dict[str, int] = {}
        bm25_score_map: dict[str, float] = {}
        max_bm25 = bm25_ranked[0][1] if bm25_ranked else 0.0
        for rank, (c, score) in enumerate(bm25_ranked, start=1):
            if c.chunk_id not in chunk_by_id:
                chunk_by_id[c.chunk_id] = c
            bm25_rank_map[c.chunk_id] = rank
            bm25_score_map[c.chunk_id] = score

        max_possible_rrf = (self.dense_weight + self.bm25_weight) / (self.rrf_k + 1)
        fused_items: list[tuple[float, RetrievedChunk]] = []

        for cid, chunk in chunk_by_id.items():
            rrf_score = 0.0
            if cid in dense_rank_map:
                rrf_score += self.dense_weight / (self.rrf_k + dense_rank_map[cid])
            if cid in bm25_rank_map:
                rrf_score += self.bm25_weight / (self.rrf_k + bm25_rank_map[cid])

            dense_sim = dense_sim_map.get(cid, 0.0)
            bm25_norm = (bm25_score_map[cid] / max_bm25) if (cid in bm25_score_map and max_bm25 > 0) else 0.0

            # Keep strong lexical matches above threshold while preserving bounded [0, 1] similarity
            rrf_norm = rrf_score / max_possible_rrf if max_possible_rrf > 0 else 0.0
            combined_sim = max(dense_sim, 0.55 * dense_sim + 0.45 * bm25_norm, rrf_norm)
            chunk.similarity = round(min(1.0, max(0.0, combined_sim)), 4)

            if min_similarity > 0.0 and dense_sim < min_similarity and cid not in bm25_rank_map:
                continue
            fused_items.append((rrf_score, chunk))

        fused_items.sort(key=lambda item: (item[0], item[1].similarity), reverse=True)
        final_chunks = [chunk for _, chunk in fused_items[:top_k]]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RetrievalResult(query=cleaned, chunks=final_chunks, latency_ms=elapsed_ms, retrieval_mode="hybrid")
