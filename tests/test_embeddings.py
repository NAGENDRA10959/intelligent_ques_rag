"""Tests for embedding model."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from embeddings.embedding_model import EmbeddingModel


class TestEmbeddingModel:
    """Test embedding generation."""

    @pytest.fixture(scope="class")
    def embed_model(self):
        """Shared embedding model for all tests in this class."""
        return EmbeddingModel("sentence-transformers/all-MiniLM-L6-v2")

    def test_single_encoding(self, embed_model):
        """Test encoding a single text."""
        embedding = embed_model.encode("What is machine learning?")
        assert isinstance(embedding, np.ndarray)
        assert embedding.shape == (384,)  # all-MiniLM-L6-v2 dimension

    def test_batch_encoding(self, embed_model):
        """Test encoding a batch of texts."""
        texts = [
            "What is machine learning?",
            "Deep learning uses neural networks.",
            "RAG combines retrieval and generation.",
        ]
        embeddings = embed_model.encode_batch(texts)
        assert embeddings.shape == (3, 384)

    def test_normalized_vectors(self, embed_model):
        """Test that embeddings are L2-normalized."""
        embedding = embed_model.encode("test text")
        norm = np.linalg.norm(embedding)
        assert abs(norm - 1.0) < 0.01, f"Norm should be ~1.0, got {norm}"

    def test_semantic_similarity(self, embed_model):
        """Test that similar texts have higher cosine similarity."""
        emb1 = embed_model.encode("machine learning algorithms")
        emb2 = embed_model.encode("ML algorithms for data analysis")
        emb3 = embed_model.encode("cooking recipes for dinner")

        # Similar topics should have higher similarity
        sim_related = np.dot(emb1, emb2)
        sim_unrelated = np.dot(emb1, emb3)

        assert sim_related > sim_unrelated, \
            f"Related texts should be more similar: {sim_related:.3f} vs {sim_unrelated:.3f}"

    def test_dimension_property(self, embed_model):
        """Test the dimension property."""
        assert embed_model.dimension == 384

    def test_empty_batch(self, embed_model):
        """Test encoding an empty batch."""
        embeddings = embed_model.encode_batch([])
        assert len(embeddings) == 0
