"""
Abstract base class for vector stores.

Provides a clean interface so that FAISS can be swapped with ChromaDB
or another vector database in the future without changing the rest of the code.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class SearchResult:
    """A single search result from the vector store."""
    chunk_id: str
    document_name: str
    page_number: int
    page_numbers: list[int]
    text: str
    similarity_score: float  # 0.0 to 1.0 (cosine similarity)


class VectorStoreBase(ABC):
    """Abstract interface for vector stores."""

    @abstractmethod
    def add(self, embeddings: np.ndarray, metadata: list[dict]) -> None:
        """Add embeddings with associated metadata."""
        pass

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[SearchResult]:
        """Search for the most similar vectors."""
        pass

    @abstractmethod
    def save(self, path: str) -> None:
        """Persist the index to disk."""
        pass

    @abstractmethod
    def load(self, path: str) -> None:
        """Load an index from disk."""
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all stored vectors and metadata."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored vectors."""
        pass
