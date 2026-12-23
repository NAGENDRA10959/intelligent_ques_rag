"""
Embedding Model — Generates vector embeddings for text using sentence-transformers.

Uses a local model (no external API calls) to keep document data private.
The embedding model is configurable via settings.
"""

import logging
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """
    Generates text embeddings using sentence-transformers.

    Default model: all-MiniLM-L6-v2 (384 dimensions, fast, good quality)
    The model runs entirely locally — no data is sent to external services.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        Args:
            model_name: HuggingFace model name for sentence-transformers.
        """
        self.model_name = model_name
        self._model = None
        self._dimension = None

    def _load_model(self):
        """Lazy-load the embedding model on first use."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}")
            start = time.time()

            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._dimension = self._model.get_embedding_dimension()

            elapsed = time.time() - start
            logger.info(
                f"Embedding model loaded in {elapsed:.1f}s "
                f"(dimension={self._dimension})"
            )

    @property
    def dimension(self) -> int:
        """Get the embedding vector dimension."""
        self._load_model()
        return self._dimension

    def encode(self, text: str) -> np.ndarray:
        """
        Encode a single text string into a vector embedding.

        Args:
            text: Text to encode.

        Returns:
            Normalized embedding vector as numpy array.
        """
        self._load_model()
        embedding = self._model.encode(
            text,
            normalize_embeddings=True,  # L2-normalize for cosine similarity
            show_progress_bar=False,
        )
        return np.array(embedding, dtype=np.float32)

    def encode_batch(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode multiple texts into embedding vectors.

        Args:
            texts: List of texts to encode.
            batch_size: Batch size for encoding.

        Returns:
            Array of normalized embedding vectors, shape (n, dimension).
        """
        if not texts:
            return np.array([], dtype=np.float32)

        self._load_model()

        start = time.time()
        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 10,
            batch_size=batch_size,
        )
        elapsed = time.time() - start

        logger.info(
            f"Encoded {len(texts)} texts in {elapsed:.2f}s "
            f"({len(texts)/elapsed:.1f} texts/sec)"
        )

        return np.array(embeddings, dtype=np.float32)
