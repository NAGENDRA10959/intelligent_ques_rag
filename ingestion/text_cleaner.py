"""
Text Cleaner — Preprocesses extracted PDF text.

Handles common PDF extraction artifacts: extra whitespace, broken hyphenation,
unicode normalization, and header/footer removal.
"""

import re
import unicodedata
import logging

logger = logging.getLogger(__name__)


class TextCleaner:
    """
    Cleans and normalizes text extracted from PDFs.

    Addresses common issues:
    - Excessive whitespace and newlines
    - Hyphenated line breaks (e.g., "infor-\\nmation" → "information")
    - Unicode normalization
    - Control characters
    """

    def clean(self, text: str) -> str:
        """
        Apply all cleaning steps to the given text.

        Args:
            text: Raw text extracted from a PDF page.

        Returns:
            Cleaned text string.
        """
        if not text or not text.strip():
            return ""

        text = self._normalize_unicode(text)
        text = self._remove_control_characters(text)
        text = self._fix_hyphenation(text)
        text = self._normalize_whitespace(text)
        text = self._remove_repeated_chars(text)
        text = text.strip()

        return text

    def _normalize_unicode(self, text: str) -> str:
        """Normalize unicode to NFC form."""
        return unicodedata.normalize("NFC", text)

    def _remove_control_characters(self, text: str) -> str:
        """Remove control characters except newlines and tabs."""
        return "".join(
            ch for ch in text
            if ch == "\n" or ch == "\t" or not unicodedata.category(ch).startswith("C")
        )

    def _fix_hyphenation(self, text: str) -> str:
        """
        Fix words broken across lines with hyphens.
        E.g., "infor-\\nmation" → "information"
        """
        # Fix hyphen at end of line followed by newline
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """
        Normalize whitespace:
        - Replace multiple spaces with single space
        - Replace 3+ newlines with double newline (paragraph break)
        - Replace single newlines within paragraphs with spaces
        """
        # Replace tabs with spaces
        text = text.replace("\t", " ")

        # Replace multiple spaces with single space
        text = re.sub(r" {2,}", " ", text)

        # Collapse 3+ newlines to double newline
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Replace single newlines (not paragraph breaks) with spaces
        # Keep double newlines as paragraph separators
        text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)

        return text

    def _remove_repeated_chars(self, text: str) -> str:
        """Remove lines that are just repeated characters (e.g., '========')."""
        lines = text.split("\n")
        cleaned_lines = []
        for line in lines:
            stripped = line.strip()
            # Skip lines that are just repeated single characters
            if stripped and len(set(stripped.replace(" ", ""))) <= 1 and len(stripped) > 3:
                continue
            cleaned_lines.append(line)
        return "\n".join(cleaned_lines)
