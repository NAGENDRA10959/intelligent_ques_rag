"""
Metadata Store — JSON-based metadata storage for vector store entries.

Maps FAISS vector indices to chunk metadata (document name, page number, text).
Stored alongside the FAISS index on disk.
"""

import json
import logging
from pathlib import Path
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)


@dataclass
class ChunkMetadata:
    """Metadata for a single chunk stored in the vector database."""
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int
    page_numbers: list[int]
    text: str


class MetadataStore:
    """
    JSON-based metadata store mapping vector IDs to chunk information.

    This avoids the need for a database while keeping metadata
    accessible for citations and source display.
    """

    def __init__(self):
        self._entries: list[ChunkMetadata] = []

    def add(self, metadata: ChunkMetadata) -> int:
        """
        Add a metadata entry. Returns the index (matching FAISS vector index).
        """
        idx = len(self._entries)
        self._entries.append(metadata)
        return idx

    def add_batch(self, metadata_list: list[ChunkMetadata]) -> list[int]:
        """Add multiple metadata entries. Returns list of indices."""
        indices = []
        for m in metadata_list:
            indices.append(self.add(m))
        return indices

    def get(self, index: int) -> ChunkMetadata | None:
        """Get metadata by index."""
        if 0 <= index < len(self._entries):
            return self._entries[index]
        return None

    def count(self) -> int:
        """Return the number of stored entries."""
        return len(self._entries)

    def clear(self):
        """Remove all entries."""
        self._entries.clear()

    def get_document_names(self) -> list[str]:
        """Get unique document names in the store."""
        return list(set(m.document_name for m in self._entries))

    def get_stats(self) -> dict:
        """Get summary statistics."""
        doc_names = set()
        page_numbers = set()
        for m in self._entries:
            doc_names.add(m.document_name)
            for p in m.page_numbers:
                page_numbers.add((m.document_name, p))

        return {
            "total_chunks": len(self._entries),
            "total_documents": len(doc_names),
            "total_pages": len(page_numbers),
            "documents": list(doc_names),
        }

    def save(self, path: str | Path):
        """Save metadata to a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = [asdict(m) for m in self._entries]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

        logger.info(f"Saved {len(self._entries)} metadata entries to {path}")

    def load(self, path: str | Path):
        """Load metadata from a JSON file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Metadata file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._entries = [
            ChunkMetadata(**entry) for entry in data
        ]

        logger.info(f"Loaded {len(self._entries)} metadata entries from {path}")
