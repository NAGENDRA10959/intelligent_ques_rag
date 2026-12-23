"""
Shared test fixtures for the Document Q&A Assistant test suite.
"""

import sys
import json
import tempfile
from pathlib import Path

import pytest

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sample_pdf_path(tmp_path):
    """Create a small sample PDF for testing."""
    import fitz

    doc = fitz.open()

    # Page 1
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Introduction to Machine Learning\n\n"
        "Machine learning is a subset of artificial intelligence that enables "
        "systems to learn and improve from experience without being explicitly "
        "programmed. It focuses on developing algorithms that can access data "
        "and learn patterns from it.\n\n"
        "Key concepts include supervised learning, unsupervised learning, "
        "and reinforcement learning.",
        fontsize=11,
    )

    # Page 2
    page2 = doc.new_page()
    page2.insert_text(
        (72, 72),
        "Deep Learning and Neural Networks\n\n"
        "Deep learning is a subset of machine learning that uses artificial "
        "neural networks with multiple layers to progressively extract "
        "higher-level features from raw input. CNNs are used for image "
        "processing while RNNs handle sequential data.\n\n"
        "Transformers have revolutionized NLP by using self-attention "
        "mechanisms to process sequences in parallel.",
        fontsize=11,
    )

    # Page 3
    page3 = doc.new_page()
    page3.insert_text(
        (72, 72),
        "Retrieval-Augmented Generation (RAG)\n\n"
        "RAG combines information retrieval with text generation. When a "
        "question is asked, the system retrieves relevant documents from "
        "a knowledge base and passes them as context to a language model.\n\n"
        "This approach reduces hallucination and provides grounded answers "
        "with source citations.",
        fontsize=11,
    )

    pdf_path = tmp_path / "test_document.pdf"
    doc.save(str(pdf_path))
    doc.close()

    return pdf_path


@pytest.fixture
def sample_pdf_bytes(sample_pdf_path):
    """Return sample PDF as bytes."""
    return sample_pdf_path.read_bytes()


@pytest.fixture
def sample_chunks():
    """Return pre-built sample chunks for testing."""
    from ingestion.chunker import Chunk

    return [
        Chunk(
            chunk_id="test_chunk_0",
            document_id="test_doc",
            document_name="test.pdf",
            page_number=1,
            page_numbers=[1],
            text="Machine learning is a subset of artificial intelligence.",
        ),
        Chunk(
            chunk_id="test_chunk_1",
            document_id="test_doc",
            document_name="test.pdf",
            page_number=2,
            page_numbers=[2],
            text="Deep learning uses neural networks with multiple layers.",
        ),
        Chunk(
            chunk_id="test_chunk_2",
            document_id="test_doc",
            document_name="test.pdf",
            page_number=3,
            page_numbers=[3],
            text="RAG combines retrieval with text generation for grounded answers.",
        ),
    ]


@pytest.fixture
def sample_training_example():
    """Return a sample training example."""
    return {
        "instruction": "Answer the question using only the provided context.",
        "context": "Machine learning enables systems to learn from data.",
        "question": "What does machine learning do?",
        "answer": "Machine learning enables systems to learn from data.",
    }
