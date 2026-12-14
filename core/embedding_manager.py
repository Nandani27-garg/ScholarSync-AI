"""Sentence Transformer embedding manager with consistent dimensionality."""

from __future__ import annotations

import logging
from typing import Optional

from config import get_config

logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[str, object] = {}


class EmbeddingManager:
    """Generates normalized semantic embeddings using Sentence Transformers."""

    def __init__(self, model_name: Optional[str] = None) -> None:
        cfg = get_config()
        self.model_name = (model_name or cfg.embedding_model).strip()
        self._dimension: Optional[int] = None

    def _get_model(self):
        if self.model_name not in _MODEL_CACHE:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading SentenceTransformer model '%s'", self.model_name)
            _MODEL_CACHE[self.model_name] = SentenceTransformer(self.model_name)
        return _MODEL_CACHE[self.model_name]

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            model = self._get_model()
            dim = model.get_sentence_embedding_dimension()
            self._dimension = int(dim) if dim else len(self.embed_query("dimension probe"))
        return self._dimension

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        if not query.strip():
            return [0.0] * self.dimension
        return self.embed_texts([query.strip()])[0]
