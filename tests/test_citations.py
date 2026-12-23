"""Tests for citation system."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from vectorstore.base import SearchResult
from retrieval.retriever import Retriever


class TestCitations:
    """Test the citation and source tracking system."""

    def test_search_result_has_citation_info(self):
        """Test that search results contain all citation fields."""
        result = SearchResult(
            chunk_id="doc1_chunk_3",
            document_name="research.pdf",
            page_number=12,
            page_numbers=[12, 13],
            text="Sample text from the document.",
            similarity_score=0.82,
        )

        assert result.document_name == "research.pdf"
        assert result.page_number == 12
        assert result.chunk_id == "doc1_chunk_3"
        assert result.similarity_score == 0.82
        assert 13 in result.page_numbers

    def test_context_includes_source_labels(self):
        """Test that built context includes source labels."""
        results = [
            SearchResult(
                chunk_id="c1", document_name="doc1.pdf",
                page_number=1, page_numbers=[1],
                text="First document content.", similarity_score=0.9
            ),
            SearchResult(
                chunk_id="c2", document_name="doc2.pdf",
                page_number=5, page_numbers=[5],
                text="Second document content.", similarity_score=0.7
            ),
        ]

        # Use a mock retriever's build_context logic
        context_parts = []
        for i, r in enumerate(results, 1):
            pages_str = ", ".join(str(p) for p in r.page_numbers)
            context_parts.append(
                f"[Source {i}] Document: {r.document_name} | "
                f"Page(s): {pages_str} | "
                f"Relevance: {r.similarity_score:.2f}\n"
                f"{r.text}"
            )
        context = "\n\n---\n\n".join(context_parts)

        assert "[Source 1]" in context
        assert "[Source 2]" in context
        assert "doc1.pdf" in context
        assert "doc2.pdf" in context
        assert "Page(s): 1" in context
        assert "Page(s): 5" in context

    def test_multi_page_citation(self):
        """Test citation for chunks spanning multiple pages."""
        result = SearchResult(
            chunk_id="c1", document_name="paper.pdf",
            page_number=3, page_numbers=[3, 4, 5],
            text="Spanning content.", similarity_score=0.85,
        )
        assert len(result.page_numbers) == 3
        assert result.page_number == 3  # Primary page

    def test_citation_similarity_score_range(self):
        """Test that similarity scores are within valid range."""
        for score in [0.0, 0.5, 1.0]:
            result = SearchResult(
                chunk_id="c", document_name="d.pdf",
                page_number=1, page_numbers=[1],
                text="t", similarity_score=score,
            )
            assert 0.0 <= result.similarity_score <= 1.0
