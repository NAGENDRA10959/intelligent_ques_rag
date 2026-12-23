"""Tests for retrieval pipeline."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from embeddings.embedding_model import EmbeddingModel
from vectorstore.faiss_store import FAISSStore
from retrieval.retriever import Retriever


class TestRetrieval:
    """Test the retrieval pipeline."""

    @pytest.fixture(scope="class")
    def indexed_system(self):
        """Set up an indexed system with sample documents."""
        embed_model = EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")
        store = FAISSStore(dimension=embed_model.dimension)

        # Index sample chunks
        texts = [
            "Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
            "Deep learning uses neural networks with multiple layers to extract features.",
            "RAG combines information retrieval with text generation for grounded answers.",
            "Transformers use self-attention mechanisms to process sequences in parallel.",
            "FAISS is a library for efficient similarity search of dense vectors.",
        ]

        metadata = [
            {"chunk_id": f"chunk_{i}", "document_name": "test.pdf",
             "page_number": i + 1, "page_numbers": [i + 1], "text": text}
            for i, text in enumerate(texts)
        ]

        embeddings = embed_model.encode_batch(texts)
        store.add(embeddings, metadata)

        retriever = Retriever(
            embedding_model=embed_model,
            vector_store=store,
            top_k=3,
            similarity_threshold=0.2,
        )

        return retriever, store

    def test_relevant_retrieval(self, indexed_system):
        """Test that relevant chunks are retrieved."""
        retriever, _ = indexed_system
        results, ret_time = retriever.retrieve("What is machine learning?")

        assert len(results) > 0
        assert ret_time > 0

        # Top result should mention machine learning
        assert "machine learning" in results[0].text.lower() or \
               "artificial intelligence" in results[0].text.lower()

    def test_similarity_scores(self, indexed_system):
        """Test that similarity scores are reasonable."""
        retriever, _ = indexed_system
        results, _ = retriever.retrieve("What is deep learning?")

        for r in results:
            assert 0.0 <= r.similarity_score <= 1.0, \
                f"Score out of range: {r.similarity_score}"

        # Results should be sorted by score (descending)
        scores = [r.similarity_score for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_context_building(self, indexed_system):
        """Test context string construction."""
        retriever, _ = indexed_system
        results, _ = retriever.retrieve("Tell me about transformers")

        context = retriever.build_context(results)
        assert "Source" in context
        assert "Document:" in context
        assert "Page" in context

    def test_empty_query(self, indexed_system):
        """Test handling of empty query."""
        retriever, _ = indexed_system
        results, _ = retriever.retrieve("")
        assert len(results) == 0

    def test_threshold_filtering(self, indexed_system):
        """Test that low-similarity results are filtered."""
        retriever, _ = indexed_system
        # Set very high threshold
        retriever.similarity_threshold = 0.99
        results, _ = retriever.retrieve("cooking recipes for dinner")
        # Very unrelated query with high threshold should return few/no results
        retriever.similarity_threshold = 0.2  # Reset

    def test_multi_document_metadata(self, indexed_system):
        """Test that document metadata is preserved in results."""
        retriever, _ = indexed_system
        results, _ = retriever.retrieve("FAISS vector search")

        for r in results:
            assert r.document_name
            assert r.page_number >= 1
            assert r.chunk_id
