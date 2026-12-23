"""
Text Chunker — Splits document text into overlapping chunks for embedding.

Chunk size and overlap are configurable. Each chunk preserves its source
document name and page number for citation purposes.
"""

import logging
from dataclasses import dataclass
from typing import Optional

from ingestion.pdf_loader import DocumentInfo, PageContent
from ingestion.text_cleaner import TextCleaner

logger = logging.getLogger(__name__)


@dataclass
class Chunk:
    """A text chunk with full provenance metadata."""
    chunk_id: str         # Unique ID: "{doc_id}_chunk_{index}"
    document_id: str
    document_name: str
    page_number: int      # Primary page this chunk comes from
    page_numbers: list[int]  # All pages this chunk spans
    text: str
    char_count: int = 0
    token_estimate: int = 0  # Rough estimate: chars / 4

    def __post_init__(self):
        self.char_count = len(self.text)
        self.token_estimate = max(1, self.char_count // 4)


class TextChunker:
    """
    Splits document text into overlapping chunks for vector embedding.

    Why chunk size and overlap matter:
    - Chunk size controls the amount of context in each embedding.
      Too small → fragments lose meaning. Too large → diluted relevance.
    - Overlap ensures information at chunk boundaries isn't lost.
      Without overlap, a sentence split across chunks would be missed by search.

    Default: 600 chars (~150 tokens) with 100 char overlap (~17%).
    These can be tuned via configuration.
    """

    def __init__(self, chunk_size: int = 600, chunk_overlap: int = 100):
        """
        Args:
            chunk_size: Maximum characters per chunk.
            chunk_overlap: Number of overlapping characters between consecutive chunks.
        """
        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")
        if chunk_overlap < 0:
            raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}")
        if chunk_overlap >= chunk_size:
            raise ValueError(
                f"chunk_overlap ({chunk_overlap}) must be less than "
                f"chunk_size ({chunk_size})"
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.cleaner = TextCleaner()

    def chunk_document(self, doc_info: DocumentInfo) -> list[Chunk]:
        """
        Split a document into overlapping text chunks.

        Strategy:
        1. Clean and concatenate all page texts (tracking page boundaries).
        2. Split the combined text into chunks with overlap.
        3. Map each chunk back to its source page(s).

        Args:
            doc_info: Loaded document with page contents.

        Returns:
            List of Chunk objects with metadata.
        """
        # Build a list of (page_number, cleaned_text) tuples
        page_texts: list[tuple[int, str]] = []
        for page in doc_info.pages:
            cleaned = self.cleaner.clean(page.text)
            if cleaned:
                page_texts.append((page.page_number, cleaned))

        if not page_texts:
            logger.warning(f"No text to chunk in '{doc_info.document_name}'")
            return []

        # Build character-to-page mapping and combined text
        combined_text = ""
        char_to_page: list[int] = []  # Maps each char index to its page number

        for page_num, text in page_texts:
            if combined_text:
                # Add space between pages
                combined_text += " "
                char_to_page.append(page_num)

            start = len(combined_text)
            combined_text += text
            char_to_page.extend([page_num] * len(text))

        # Split into chunks with overlap
        chunks: list[Chunk] = []
        step = self.chunk_size - self.chunk_overlap
        chunk_index = 0

        pos = 0
        while pos < len(combined_text):
            end = min(pos + self.chunk_size, len(combined_text))

            # Try to break at a word/sentence boundary (look back from end)
            if end < len(combined_text):
                # Find the last space or period within the chunk
                break_pos = end
                for i in range(end - 1, max(pos + self.chunk_size // 2, pos), -1):
                    if combined_text[i] in ". \n":
                        break_pos = i + 1
                        break
                end = break_pos

            chunk_text = combined_text[pos:end].strip()

            if chunk_text:
                # Determine which pages this chunk spans
                chunk_pages = sorted(set(
                    char_to_page[i] for i in range(pos, min(end, len(char_to_page)))
                ))

                chunk = Chunk(
                    chunk_id=f"{doc_info.document_id}_chunk_{chunk_index}",
                    document_id=doc_info.document_id,
                    document_name=doc_info.document_name,
                    page_number=chunk_pages[0],  # Primary page
                    page_numbers=chunk_pages,
                    text=chunk_text,
                )
                chunks.append(chunk)
                chunk_index += 1

            pos += step
            if pos >= end and end >= len(combined_text):
                break

        logger.info(
            f"Chunked '{doc_info.document_name}': {len(chunks)} chunks "
            f"(size={self.chunk_size}, overlap={self.chunk_overlap})"
        )

        return chunks
