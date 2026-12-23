"""
Central configuration for the Document Q&A Assistant.

All settings can be overridden via environment variables or a .env file.
This ensures no secrets or API keys are hard-coded in the source.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Load .env file if present
load_dotenv()

# Project root directory
PROJECT_ROOT = Path(__file__).parent.parent.resolve()


@dataclass
class Settings:
    """Application settings with sensible defaults for CPU-only environment."""

    # --- Model Configuration ---
    # Base pretrained model (from HuggingFace Hub)
    model_name: str = os.getenv("MODEL_NAME", "HuggingFaceTB/SmolLM2-360M-Instruct")

    # Path to our fine-tuned LoRA adapter (relative to PROJECT_ROOT)
    custom_model_path: str = os.getenv("CUSTOM_MODEL_PATH", "models/custom_rag_model")

    # Embedding model for vector search
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # --- RAG Configuration ---
    # Chunk size in characters (approximately 500-800 tokens)
    # Smaller chunks = more precise retrieval but less context per chunk
    # Larger chunks = more context but potentially less relevant results
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "600"))

    # Overlap between chunks in characters
    # Overlap prevents information loss at chunk boundaries
    # 10-20% of chunk_size is typical
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))

    # Number of top results to retrieve from vector search
    top_k: int = int(os.getenv("TOP_K", "5"))

    # Minimum similarity score to consider a chunk relevant (0.0 to 1.0)
    # Below this threshold, the system refuses to answer
    similarity_threshold: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.3"))

    # --- Generation Configuration ---
    # Temperature for LLM generation (0.0 = deterministic, 1.0 = creative)
    temperature: float = float(os.getenv("TEMPERATURE", "0.7"))

    # Maximum new tokens to generate per response
    max_new_tokens: int = int(os.getenv("MAX_NEW_TOKENS", "256"))

    # --- Paths ---
    upload_dir: str = os.getenv("UPLOAD_DIR", "data/uploads")
    index_dir: str = os.getenv("INDEX_DIR", "data/index")

    # --- Derived paths (computed from PROJECT_ROOT) ---
    @property
    def upload_path(self) -> Path:
        return PROJECT_ROOT / self.upload_dir

    @property
    def index_path(self) -> Path:
        return PROJECT_ROOT / self.index_dir

    @property
    def custom_model_full_path(self) -> Path:
        return PROJECT_ROOT / self.custom_model_path

    def ensure_directories(self):
        """Create necessary directories if they don't exist."""
        self.upload_path.mkdir(parents=True, exist_ok=True)
        self.index_path.mkdir(parents=True, exist_ok=True)
        (PROJECT_ROOT / "models").mkdir(parents=True, exist_ok=True)

    def __str__(self) -> str:
        return (
            f"Settings:\n"
            f"  Model: {self.model_name}\n"
            f"  Custom Model: {self.custom_model_path}\n"
            f"  Embedding Model: {self.embedding_model}\n"
            f"  Chunk Size: {self.chunk_size}\n"
            f"  Chunk Overlap: {self.chunk_overlap}\n"
            f"  Top K: {self.top_k}\n"
            f"  Similarity Threshold: {self.similarity_threshold}\n"
            f"  Temperature: {self.temperature}\n"
            f"  Max New Tokens: {self.max_new_tokens}\n"
        )


# Singleton instance
_settings = None


def get_settings() -> Settings:
    """Get the global settings instance (lazy singleton)."""
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_directories()
    return _settings
