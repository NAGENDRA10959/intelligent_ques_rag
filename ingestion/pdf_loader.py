"""
PDF Loader — Extracts text from PDF documents page by page.

Uses PyMuPDF (fitz) for robust text extraction with metadata preservation.
Handles edge cases: empty pages, corrupted PDFs, scanned PDFs with no text.
"""

import uuid
import logging
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class PageContent:
    """Represents extracted text from a single PDF page."""
    document_id: str
    document_name: str
    page_number: int  # 1-indexed
    text: str
    char_count: int = 0

    def __post_init__(self):
        self.char_count = len(self.text)


@dataclass
class DocumentInfo:
    """Metadata about a loaded PDF document."""
    document_id: str
    document_name: str
    file_path: str
    total_pages: int
    pages_with_text: int
    total_characters: int
    pages: list[PageContent] = field(default_factory=list)


class PDFLoader:
    """
    Extracts text from PDF documents using PyMuPDF.

    Features:
    - Page-by-page extraction preserving page numbers
    - Document metadata tracking
    - Graceful handling of empty/corrupted/scanned PDFs
    - Unique document IDs for multi-document support
    """

    def load(self, file_path: str | Path) -> DocumentInfo:
        """
        Load a PDF file and extract text from all pages.

        Args:
            file_path: Path to the PDF file.

        Returns:
            DocumentInfo with extracted pages and metadata.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is not a valid PDF.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"PDF file not found: {file_path}")

        if file_path.suffix.lower() != ".pdf":
            raise ValueError(f"Not a PDF file: {file_path}")

        document_id = str(uuid.uuid4())[:8]
        document_name = file_path.name

        logger.info(f"Loading PDF: {document_name} (ID: {document_id})")

        try:
            doc = fitz.open(str(file_path))
        except Exception as e:
            raise ValueError(f"Failed to open PDF '{document_name}': {e}")

        pages: list[PageContent] = []
        total_characters = 0
        pages_with_text = 0

        try:
            for page_num in range(len(doc)):
                try:
                    page = doc[page_num]
                    text = page.get_text("text")

                    # Clean basic whitespace issues
                    text = text.strip()

                    page_content = PageContent(
                        document_id=document_id,
                        document_name=document_name,
                        page_number=page_num + 1,  # 1-indexed
                        text=text,
                    )

                    pages.append(page_content)
                    total_characters += page_content.char_count

                    if text:
                        pages_with_text += 1

                except Exception as e:
                    logger.warning(
                        f"Failed to extract text from page {page_num + 1} "
                        f"of '{document_name}': {e}"
                    )
                    # Add empty page entry so page numbers are preserved
                    pages.append(PageContent(
                        document_id=document_id,
                        document_name=document_name,
                        page_number=page_num + 1,
                        text="",
                    ))
        finally:
            doc.close()

        if pages_with_text == 0:
            logger.warning(
                f"No extractable text found in '{document_name}'. "
                f"This may be a scanned PDF without OCR."
            )

        doc_info = DocumentInfo(
            document_id=document_id,
            document_name=document_name,
            file_path=str(file_path),
            total_pages=len(pages),
            pages_with_text=pages_with_text,
            total_characters=total_characters,
            pages=pages,
        )

        logger.info(
            f"Loaded '{document_name}': {doc_info.total_pages} pages, "
            f"{pages_with_text} with text, {total_characters} chars"
        )

        return doc_info

    def load_from_bytes(self, file_bytes: bytes, filename: str) -> DocumentInfo:
        """
        Load a PDF from bytes (e.g., from Streamlit file uploader).

        Args:
            file_bytes: Raw PDF bytes.
            filename: Original filename for metadata.

        Returns:
            DocumentInfo with extracted pages and metadata.
        """
        document_id = str(uuid.uuid4())[:8]

        logger.info(f"Loading PDF from bytes: {filename} (ID: {document_id})")

        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as e:
            raise ValueError(f"Failed to open PDF '{filename}': {e}")

        pages: list[PageContent] = []
        total_characters = 0
        pages_with_text = 0

        try:
            for page_num in range(len(doc)):
                try:
                    page = doc[page_num]
                    text = page.get_text("text").strip()

                    page_content = PageContent(
                        document_id=document_id,
                        document_name=filename,
                        page_number=page_num + 1,
                        text=text,
                    )

                    pages.append(page_content)
                    total_characters += page_content.char_count

                    if text:
                        pages_with_text += 1

                except Exception as e:
                    logger.warning(
                        f"Failed to extract page {page_num + 1} of '{filename}': {e}"
                    )
                    pages.append(PageContent(
                        document_id=document_id,
                        document_name=filename,
                        page_number=page_num + 1,
                        text="",
                    ))
        finally:
            doc.close()

        if pages_with_text == 0:
            logger.warning(
                f"No extractable text in '{filename}'. May be a scanned PDF."
            )

        doc_info = DocumentInfo(
            document_id=document_id,
            document_name=filename,
            file_path="(uploaded)",
            total_pages=len(pages),
            pages_with_text=pages_with_text,
            total_characters=total_characters,
            pages=pages,
        )

        logger.info(
            f"Loaded '{filename}': {doc_info.total_pages} pages, "
            f"{pages_with_text} with text, {total_characters} chars"
        )

        return doc_info
