"""
FAISS Vector Store — Stores and searches document chunk embeddings.

Uses FAISS IndexFlatIP (inner product) with L2-normalized vectors,
which is equivalent to cosine similarity. Exact search (no approximation)
is used since document collections are typically small enough.
"""

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import faiss

from vectorstore.base import VectorStoreBase, SearchResult
from vectorstore.metadata import MetadataStore, ChunkMetadata

logger = logging.getLogger(__name__)


class FAISSStore(VectorStoreBase):
    """
    FAISS-backed vector store for document chunk embeddings.

    Uses IndexFlatIP (inner product) with normalized vectors for cosine similarity.
    Metadata is stored in a companion JSON file alongside the FAISS index.
    """

    def __init__(self, dimension: int = 384):
        """
        Args:
            dimension: Embedding vector dimension (384 for all-MiniLM-L6-v2).
        """
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.metadata = MetadataStore()

    def add(self, embeddings: np.ndarray, metadata: list[dict]) -> None:
        """
        Add embeddings with associated metadata to the store.

        Args:
            embeddings: Array of shape (n, dimension), should be L2-normalized.
            metadata: List of dicts with keys matching ChunkMetadata fields.
        """
        if len(embeddings) == 0:
            return

        if len(embeddings) != len(metadata):
            raise ValueError(
                f"Embeddings count ({len(embeddings)}) != metadata count ({len(metadata)})"
            )

        # Ensure correct dtype
        embeddings = np.array(embeddings, dtype=np.float32)

        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        if embeddings.shape[1] != self.dimension:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimension}, "
                f"got {embeddings.shape[1]}"
            )

        start = time.time()

        # Add to FAISS index
        self.index.add(embeddings)

        # Add metadata
        for m in metadata:
            chunk_meta = ChunkMetadata(
                chunk_id=m["chunk_id"],
                document_id=m.get("document_id", ""),
                document_name=m["document_name"],
                page_number=m["page_number"],
                page_numbers=m.get("page_numbers", [m["page_number"]]),
                text=m["text"],
            )
            self.metadata.add(chunk_meta)

        elapsed = time.time() - start
        logger.info(
            f"Added {len(embeddings)} vectors to FAISS index "
            f"(total: {self.index.ntotal}) in {elapsed:.3f}s"
        )

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """
        Search for the most similar vectors.

        Args:
            query_embedding: Query vector, should be L2-normalized.
            top_k: Number of results to return.

        Returns:
            List of SearchResult objects sorted by similarity (highest first).
        """
        if self.index.ntotal == 0:
            logger.warning("Search called on empty index")
            return []

        query = np.array(query_embedding, dtype=np.float32)
        if query.ndim == 1:
            query = query.reshape(1, -1)

        # Limit top_k to available vectors
        k = min(top_k, self.index.ntotal)

        start = time.time()
        scores, indices = self.index.search(query, k)
        elapsed = time.time() - start

        results: list[SearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue

            meta = self.metadata.get(int(idx))
            if meta is None:
                continue

            results.append(SearchResult(
                chunk_id=meta.chunk_id,
                document_name=meta.document_name,
                page_number=meta.page_number,
                page_numbers=meta.page_numbers,
                text=meta.text,
                similarity_score=float(score),
            ))

        logger.debug(
            f"Search returned {len(results)} results in {elapsed:.4f}s"
        )

        return results

    def save(self, path: str | Path) -> None:
        """
        Save the FAISS index and metadata to disk.

        Creates two files:
        - {path}/faiss.index — the FAISS index
        - {path}/metadata.json — the metadata store
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        index_path = path / "faiss.index"
        metadata_path = path / "metadata.json"

        faiss.write_index(self.index, str(index_path))
        self.metadata.save(metadata_path)

        logger.info(
            f"Saved FAISS store to {path} "
            f"({self.index.ntotal} vectors)"
        )

    def load(self, path: str | Path) -> None:
        """
        Load a FAISS index and metadata from disk.

        Args:
            path: Directory containing faiss.index and metadata.json.
        """
        path = Path(path)
        index_path = path / "faiss.index"
        metadata_path = path / "metadata.json"

        if not index_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {index_path}")
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")

        self.index = faiss.read_index(str(index_path))
        self.dimension = self.index.d
        self.metadata.load(metadata_path)

        logger.info(
            f"Loaded FAISS store from {path} "
            f"({self.index.ntotal} vectors)"
        )

    def clear(self) -> None:
        """Clear all vectors and metadata."""
        self.index = faiss.IndexFlatIP(self.dimension)
        self.metadata.clear()
        logger.info("Cleared FAISS store")

    def count(self) -> int:
        """Return the number of stored vectors."""
        return self.index.ntotal

    def get_stats(self) -> dict:
        """Get comprehensive statistics about the store."""
        meta_stats = self.metadata.get_stats()
        return {
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            **meta_stats,
        }
