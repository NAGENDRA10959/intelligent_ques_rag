"""
Reranker — Optional reranking of retrieved results.

Currently implements a pass-through (no reranking).
Can be extended with a cross-encoder model for improved relevance.
"""

import logging

from vectorstore.base import SearchResult

logger = logging.getLogger(__name__)


class Reranker:
    """
    Optional reranker for improving retrieval quality.

    Current implementation: pass-through (results are returned as-is).
    Future enhancement: use a cross-encoder model to rerank results
    based on query-document relevance.
    """

    def rerank(
        self, query: str, results: list[SearchResult]
    ) -> list[SearchResult]:
        """
        Rerank search results (currently pass-through).

        Args:
            query: The user's question.
            results: List of search results from the retriever.

        Returns:
            Reranked list of search results.
        """
        # Pass-through: return results as-is (already sorted by similarity)
        logger.debug(f"Reranker pass-through: {len(results)} results")
        return results
