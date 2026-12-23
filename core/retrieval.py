"""Hybrid retrieval module: BM25 + ChromaDB dense embeddings (RRF), deduplication, and optional Cross-Encoder reranking."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from config import get_config
from core.embedding_manager import EmbeddingManager
from core.vector_store import VectorStore
from database.models import RetrievedChunk

logger = logging.getLogger(__name__)
_RERANKER_CACHE: dict[tuple[str, bool], object] = {}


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


def deduplicate_chunks(chunks: list[RetrievedChunk], max_jaccard: float = 0.88) -> list[RetrievedChunk]:
    """
    Remove exact and near-duplicate chunks while preserving ranking order.

    Chunks with identical normalized text or token Jaccard similarity >= ``max_jaccard``
    are collapsed so context slots contain diverse, non-repetitive passages.
    """
    unique: list[RetrievedChunk] = []
    seen_texts: set[str] = set()
    seen_token_sets: list[set[str]] = []

    for chunk in chunks:
        norm = re.sub(r"\s+", " ", (chunk.text or "").lower()).strip()
        if not norm or norm in seen_texts:
            continue
        toks = {w for w in re.findall(r"[a-z0-9]{2,}", norm)}
        is_dup = False
        if toks:
            for prev_toks in seen_token_sets:
                union_len = len(toks | prev_toks)
                if union_len > 0 and (len(toks & prev_toks) / union_len) >= max_jaccard:
                    is_dup = True
                    break
        if is_dup:
            continue
        seen_texts.add(norm)
        seen_token_sets.append(toks)
        unique.append(chunk)
    return unique


class CrossEncoderReranker:
    """Optional lightweight cross-encoder reranker (e.g. ms-marco-MiniLM-L-6-v2)."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        local_files_only: Optional[bool] = None,
    ) -> None:
        cfg = get_config()
        self.model_name = (model_name or cfg.reranker_model).strip()
        self.local_files_only = cfg.local_files_only if local_files_only is None else bool(local_files_only)

    def _get_model(self):
        key = (self.model_name, self.local_files_only)
        if key not in _RERANKER_CACHE:
            from sentence_transformers import CrossEncoder

            _RERANKER_CACHE[key] = CrossEncoder(self.model_name, local_files_only=self.local_files_only)
        return _RERANKER_CACHE[key]

    def rerank(self, query: str, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not chunks:
            return []
        model = self._get_model()
        pairs = [(query, c.text) for c in chunks]
        scores = model.predict(pairs)
        rescored: list[tuple[float, RetrievedChunk]] = []
        for chunk, raw_score in zip(chunks, scores):
            # Sigmoid-normalize logit into bounded [0, 1] while preserving rerank order
            s = float(raw_score)
            prob = 1.0 / (1.0 + pow(2.718281828, max(-20.0, min(20.0, -s))))
            chunk.similarity = round(max(chunk.similarity * 0.25, prob), 4)
            rescored.append((s, chunk))
        rescored.sort(key=lambda pair: pair[0], reverse=True)
        return [c for _, c in rescored]


@dataclass
class RetrievalResult:
    query: str
    chunks: list[RetrievedChunk]
    latency_ms: float
    retrieval_mode: str = "hybrid"
    reranked: bool = False


class SemanticRetriever:
    """Retrieves top-K chunks using Hybrid BM25 + Dense Vector Search fused via RRF."""

    def __init__(
        self,
        embedding_manager: Optional[EmbeddingManager] = None,
        vector_store: Optional[VectorStore] = None,
        rrf_k: int = 60,
        dense_weight: float = 1.0,
        bm25_weight: float = 1.0,
        enable_reranker: Optional[bool] = None,
        reranker_model: Optional[str] = None,
        reranker: Optional[Any] = None,
    ) -> None:
        cfg = get_config()
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.vector_store = vector_store or VectorStore()
        self.rrf_k = max(1, int(rrf_k))
        self.dense_weight = float(dense_weight)
        self.bm25_weight = float(bm25_weight)
        self.enable_reranker = cfg.enable_reranker if enable_reranker is None else bool(enable_reranker)
        self.reranker = reranker or (
            CrossEncoderReranker(model_name=reranker_model, local_files_only=cfg.local_files_only)
            if self.enable_reranker
            else None
        )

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
                overlap = q_set & set(doc_toks)
                if overlap:
                    scored.append((chunk, len(overlap) / len(q_set)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored

    def _maybe_rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        use_reranker: Optional[bool],
    ) -> tuple[list[RetrievedChunk], bool]:
        should_rerank = self.enable_reranker if use_reranker is None else bool(use_reranker)
        if not should_rerank or len(chunks) <= 1:
            return chunks, False
        reranker = self.reranker or CrossEncoderReranker()
        try:
            return reranker.rerank(query, chunks), True
        except Exception as exc:
            logger.warning("Cross-encoder reranker unavailable; falling back to RRF ranking: %s", exc)
            return chunks, False

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        document_ids: Optional[list[int]] = None,
        project_id: Optional[int] = None,
        min_similarity: float = 0.0,
        mode: str = "hybrid",
        use_reranker: Optional[bool] = None,
    ) -> RetrievalResult:
        cleaned = (query or "").strip()
        if not cleaned:
            return RetrievalResult(query="", chunks=[], latency_ms=0.0, retrieval_mode=mode)

        t0 = time.perf_counter()
        query_emb = self.embedding_manager.embed_query(cleaned)
        fetch_k = max(top_k * 2, top_k + 6)

        if mode == "dense":
            chunks = self.vector_store.query(
                query_embedding=query_emb,
                top_k=fetch_k,
                document_ids=document_ids,
                project_id=project_id,
            )
            if min_similarity > 0.0:
                chunks = [c for c in chunks if c.similarity >= min_similarity]
            chunks = deduplicate_chunks(chunks)
            chunks, reranked = self._maybe_rerank(cleaned, chunks, use_reranker)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return RetrievalResult(
                query=cleaned,
                chunks=chunks[:top_k],
                latency_ms=elapsed_ms,
                retrieval_mode="dense",
                reranked=reranked,
            )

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
            rrf_norm = rrf_score / max_possible_rrf if max_possible_rrf > 0 else 0.0
            combined_sim = max(dense_sim, 0.55 * dense_sim + 0.45 * bm25_norm, rrf_norm)
            chunk.similarity = round(min(1.0, max(0.0, combined_sim)), 4)

            if min_similarity > 0.0 and dense_sim < min_similarity and cid not in bm25_rank_map:
                continue
            fused_items.append((rrf_score, chunk))

        fused_items.sort(key=lambda item: (item[0], item[1].similarity), reverse=True)
        deduped = deduplicate_chunks([chunk for _, chunk in fused_items[:fetch_k]])
        reranked_chunks, reranked = self._maybe_rerank(cleaned, deduped, use_reranker)
        final_chunks = reranked_chunks[:top_k]
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return RetrievalResult(
            query=cleaned,
            chunks=final_chunks,
            latency_ms=elapsed_ms,
            retrieval_mode="hybrid",
            reranked=reranked,
        )
