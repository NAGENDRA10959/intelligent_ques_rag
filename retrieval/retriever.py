"""
Retriever — Orchestrates the search pipeline from question to relevant chunks.

Converts user questions to embeddings, searches the vector store,
and filters results by similarity threshold.
"""

import logging
import time
from typing import Optional

from embeddings.embedding_model import EmbeddingModel
from vectorstore.faiss_store import FAISSStore
from vectorstore.base import SearchResult

logger = logging.getLogger(__name__)


class Retriever:
    """
    Retrieves relevant document chunks for a given question.

    Pipeline:
    1. Encode question → embedding
    2. Search FAISS for top-K similar chunks
    3. Filter by similarity threshold
    4. Return results with metadata for citations
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: FAISSStore,
        top_k: int = 5,
        similarity_threshold: float = 0.3,
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(self, question: str) -> tuple[list[SearchResult], float]:
        """
        Retrieve relevant chunks for a question.

        Args:
            question: User's question text.

        Returns:
            Tuple of (filtered_results, retrieval_time_seconds).
            Results are sorted by similarity (highest first).
        """
        if not question or not question.strip():
            logger.warning("Empty question received")
            return [], 0.0

        start = time.time()

        # Step 1: Encode the question
        query_embedding = self.embedding_model.encode(question)

        # Step 2: Search the vector store
        raw_results = self.vector_store.search(query_embedding, top_k=self.top_k)

        # Step 3: Filter by similarity threshold
        filtered_results = [
            r for r in raw_results
            if r.similarity_score >= self.similarity_threshold
        ]

        elapsed = time.time() - start

        logger.info(
            f"Retrieved {len(filtered_results)}/{len(raw_results)} chunks "
            f"above threshold {self.similarity_threshold} in {elapsed:.3f}s"
        )

        if filtered_results:
            logger.debug(
                f"Top result: score={filtered_results[0].similarity_score:.3f}, "
                f"doc={filtered_results[0].document_name}, "
                f"page={filtered_results[0].page_number}"
            )

        return filtered_results, elapsed

    def build_context(self, results: list[SearchResult]) -> str:
        """
        Build a context string from retrieved results for the LLM prompt.

        Each chunk is labeled with its source for citation purposes.

        Args:
            results: List of search results.

        Returns:
            Formatted context string.
        """
        if not results:
            return ""

        context_parts = []
        for i, result in enumerate(results, 1):
            pages_str = ", ".join(str(p) for p in result.page_numbers)
            context_parts.append(
                f"[Source {i}] Document: {result.document_name} | "
                f"Page(s): {pages_str} | "
                f"Relevance: {result.similarity_score:.2f}\n"
                f"{result.text}"
            )

        return "\n\n---\n\n".join(context_parts)
