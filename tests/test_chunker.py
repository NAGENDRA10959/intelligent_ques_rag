"""Tests for text chunker."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from ingestion.pdf_loader import PDFLoader
from ingestion.chunker import TextChunker


class TestTextChunker:
    """Test text chunking with various configurations."""

    def test_basic_chunking(self, sample_pdf_path):
        """Test that chunking produces chunks."""
        loader = PDFLoader()
        doc = loader.load(sample_pdf_path)

        chunker = TextChunker(chunk_size=200, chunk_overlap=50)
        chunks = chunker.chunk_document(doc)

        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.text
            assert chunk.document_name == "test_document.pdf"
            assert chunk.page_number >= 1

    def test_chunk_size_respected(self, sample_pdf_path):
        """Test that chunks don't greatly exceed the configured size."""
        loader = PDFLoader()
        doc = loader.load(sample_pdf_path)

        chunk_size = 300
        chunker = TextChunker(chunk_size=chunk_size, chunk_overlap=50)
        chunks = chunker.chunk_document(doc)

        for chunk in chunks:
            # Allow some margin for word-boundary breaking
            assert len(chunk.text) <= chunk_size * 1.3, \
                f"Chunk too large: {len(chunk.text)} > {chunk_size * 1.3}"

    def test_chunk_ids_unique(self, sample_pdf_path):
        """Test that all chunk IDs are unique."""
        loader = PDFLoader()
        doc = loader.load(sample_pdf_path)

        chunker = TextChunker(chunk_size=200, chunk_overlap=50)
        chunks = chunker.chunk_document(doc)

        ids = [c.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_page_numbers_in_chunks(self, sample_pdf_path):
        """Test that chunks have valid page numbers."""
        loader = PDFLoader()
        doc = loader.load(sample_pdf_path)

        chunker = TextChunker(chunk_size=200, chunk_overlap=50)
        chunks = chunker.chunk_document(doc)

        for chunk in chunks:
            assert chunk.page_number >= 1
            assert chunk.page_number <= doc.total_pages
            assert len(chunk.page_numbers) >= 1

    def test_configurable_overlap(self, sample_pdf_path):
        """Test that different overlaps produce different chunk counts."""
        loader = PDFLoader()
        doc = loader.load(sample_pdf_path)

        chunks_small_overlap = TextChunker(chunk_size=200, chunk_overlap=20).chunk_document(doc)
        chunks_large_overlap = TextChunker(chunk_size=200, chunk_overlap=100).chunk_document(doc)

        # More overlap should produce more chunks (or at least same)
        assert len(chunks_large_overlap) >= len(chunks_small_overlap)

    def test_invalid_config(self):
        """Test validation of chunk configuration."""
        with pytest.raises(ValueError):
            TextChunker(chunk_size=0, chunk_overlap=0)

        with pytest.raises(ValueError):
            TextChunker(chunk_size=100, chunk_overlap=100)

        with pytest.raises(ValueError):
            TextChunker(chunk_size=100, chunk_overlap=200)

    def test_token_estimate(self, sample_pdf_path):
        """Test that token estimates are computed."""
        loader = PDFLoader()
        doc = loader.load(sample_pdf_path)

        chunker = TextChunker(chunk_size=300, chunk_overlap=50)
        chunks = chunker.chunk_document(doc)

        for chunk in chunks:
            assert chunk.token_estimate > 0
            assert chunk.char_count > 0
