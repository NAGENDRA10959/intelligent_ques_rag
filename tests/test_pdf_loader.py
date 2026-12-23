"""Tests for PDF loader."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from ingestion.pdf_loader import PDFLoader


class TestPDFLoader:
    """Test PDF text extraction and metadata."""

    def test_load_pdf_from_path(self, sample_pdf_path):
        """Test loading a PDF from file path."""
        loader = PDFLoader()
        doc = loader.load(sample_pdf_path)

        assert doc.total_pages == 3
        assert doc.document_name == "test_document.pdf"
        assert doc.pages_with_text > 0
        assert doc.total_characters > 0
        assert len(doc.pages) == 3

    def test_load_pdf_from_bytes(self, sample_pdf_bytes):
        """Test loading a PDF from bytes (Streamlit upload)."""
        loader = PDFLoader()
        doc = loader.load_from_bytes(sample_pdf_bytes, "uploaded.pdf")

        assert doc.total_pages == 3
        assert doc.document_name == "uploaded.pdf"
        assert doc.pages_with_text > 0

    def test_page_numbers_preserved(self, sample_pdf_path):
        """Test that page numbers are 1-indexed and preserved."""
        loader = PDFLoader()
        doc = loader.load(sample_pdf_path)

        for i, page in enumerate(doc.pages):
            assert page.page_number == i + 1  # 1-indexed

    def test_page_text_content(self, sample_pdf_path):
        """Test that page text contains expected content."""
        loader = PDFLoader()
        doc = loader.load(sample_pdf_path)

        # Page 1 should mention machine learning
        assert "machine learning" in doc.pages[0].text.lower() or \
               "Machine learning" in doc.pages[0].text

    def test_document_id_unique(self, sample_pdf_path):
        """Test that document IDs are unique across loads."""
        loader = PDFLoader()
        doc1 = loader.load(sample_pdf_path)
        doc2 = loader.load(sample_pdf_path)
        assert doc1.document_id != doc2.document_id

    def test_file_not_found(self):
        """Test error handling for missing files."""
        loader = PDFLoader()
        with pytest.raises(FileNotFoundError):
            loader.load("nonexistent.pdf")

    def test_non_pdf_file(self, tmp_path):
        """Test error handling for non-PDF files."""
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("not a pdf")

        loader = PDFLoader()
        with pytest.raises(ValueError, match="Not a PDF"):
            loader.load(txt_file)
