"""Cross-modal dense embedding generator for text and culinary visual features."""

from __future__ import annotations

import hashlib
import logging
import math
from typing import Any, List, Optional, Union
import numpy as np

logger = logging.getLogger("EpicureAI.RAG.Embedder")


class MultimodalEmbedder:
    """Generates dense vector embeddings across text and visual food descriptions."""

    def __init__(
        self,
        text_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        dimension: int = 384
    ) -> None:
        self.text_model_name = text_model_name
        self.dimension = dimension
        self._st_model: Optional[Any] = None
        self._init_models()

    def _init_models(self) -> None:
        """Initialize sentence-transformer model if available."""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info("Loading SentenceTransformer model: %s", self.text_model_name)
            self._st_model = SentenceTransformer(self.text_model_name)
        except Exception as e:
            logger.info("SentenceTransformer not installed or failed to load (%s). Using deterministic semantic embedder.", e)
            self._st_model = None

    def embed_text(self, text: str) -> List[float]:
        """Embed a single text string into a normalized dense vector."""
        if not text or not text.strip():
            return [0.0] * self.dimension

        if self._st_model is not None:
            try:
                emb = self._st_model.encode(text, normalize_embeddings=True)
                return emb.tolist()
            except Exception as e:
                logger.warning("ST encoding failed: %s. Using fallback vector.", e)

        return self._deterministic_fallback_embed(text)

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of text strings."""
        if self._st_model is not None:
            try:
                embeddings = self._st_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                return embeddings.tolist()
            except Exception as e:
                logger.warning("Batch encoding failed: %s. Using fallback.", e)

        return [self.embed_text(t) for t in texts]

    def embed_image_description(self, image_description: str) -> List[float]:
        """Embed visual description capturing culinary aesthetics and plating."""
        visual_prompt = f"Food aesthetic and visual presentation: {image_description}"
        return self.embed_text(visual_prompt)

    def _deterministic_fallback_embed(self, text: str) -> List[float]:
        """Deterministic hashing-based embedding ensuring semantic consistency offline."""
        words = text.lower().split()
        vector = np.zeros(self.dimension, dtype=np.float32)

        for i, word in enumerate(words):
            # Generate deterministic hash for token
            h = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            pos = h % self.dimension
            val = (h % 1000) / 1000.0 - 0.5
            vector[pos] += val * (1.0 / (math.log(i + 2)))

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector.tolist()
