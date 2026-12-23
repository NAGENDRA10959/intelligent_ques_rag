"""
Retrieval Evaluation — Measures the quality of document chunk retrieval.

Tests whether the retrieval pipeline returns relevant chunks for known questions.
Measures Precision@K, Recall@K, and retrieval success rate.
"""

import json
import time
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from embeddings.embedding_model import EmbeddingModel
from vectorstore.faiss_store import FAISSStore
from ingestion.pdf_loader import PDFLoader
from ingestion.chunker import TextChunker
from config.settings import get_settings

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_retrieval_eval_dataset() -> list[dict]:
    """
    Create evaluation examples mapping questions to expected document content.
    These are used to verify retrieval quality against indexed documents.
    """
    return [
        {
            "question": "What is machine learning?",
            "expected_keywords": ["machine learning", "learn", "algorithms", "data"],
            "description": "Basic ML definition"
        },
        {
            "question": "How does RAG work?",
            "expected_keywords": ["retrieval", "generation", "documents", "context"],
            "description": "RAG explanation"
        },
        {
            "question": "What is deep learning?",
            "expected_keywords": ["deep learning", "neural networks", "layers"],
            "description": "Deep learning definition"
        },
        {
            "question": "What are embeddings used for?",
            "expected_keywords": ["embedding", "vector", "representation", "semantic"],
            "description": "Embeddings explanation"
        },
        {
            "question": "What is transfer learning?",
            "expected_keywords": ["transfer", "pretrained", "task", "model"],
            "description": "Transfer learning"
        },
    ]


def evaluate_retrieval(index_path: str | Path | None = None):
    """
    Evaluate retrieval quality on the indexed documents.
    
    Args:
        index_path: Path to the FAISS index directory. If None, uses default.
    """
    settings = get_settings()
    index_path = Path(index_path) if index_path else settings.index_path

    print("=" * 60)
    print("Retrieval Evaluation")
    print("=" * 60)

    # Load vector store
    store = FAISSStore()
    try:
        store.load(str(index_path))
        print(f"Loaded index: {store.count()} vectors")
    except FileNotFoundError:
        print(f"ERROR: No index found at {index_path}")
        print("Upload and index documents first via the Streamlit app.")
        return None

    # Load embedding model
    embed_model = EmbeddingModel(settings.embedding_model)

    eval_data = create_retrieval_eval_dataset()
    results = []

    for item in eval_data:
        query_emb = embed_model.encode(item["question"])
        search_results = store.search(query_emb, top_k=settings.top_k)

        # Check if any result contains expected keywords
        hits = 0
        for r in search_results:
            text_lower = r.text.lower()
            keyword_matches = sum(
                1 for kw in item["expected_keywords"]
                if kw.lower() in text_lower
            )
            if keyword_matches >= 2:  # At least 2 keywords match
                hits += 1

        precision_at_k = hits / len(search_results) if search_results else 0
        recall = 1.0 if hits > 0 else 0.0

        results.append({
            "question": item["question"],
            "description": item["description"],
            "total_results": len(search_results),
            "relevant_results": hits,
            "precision_at_k": round(precision_at_k, 4),
            "recall": recall,
            "top_score": round(search_results[0].similarity_score, 4) if search_results else 0,
        })

        print(f"\n  Q: {item['question']}")
        print(f"    Relevant: {hits}/{len(search_results)} | "
              f"P@K: {precision_at_k:.2f} | Top score: "
              f"{search_results[0].similarity_score:.3f}" if search_results else "No results")

    # Summary
    avg_precision = sum(r["precision_at_k"] for r in results) / max(len(results), 1)
    success_rate = sum(1 for r in results if r["recall"] > 0) / max(len(results), 1)

    summary = {
        "total_queries": len(results),
        "avg_precision_at_k": round(avg_precision, 4),
        "retrieval_success_rate": round(success_rate, 4),
        "details": results,
    }

    print(f"\n{'=' * 60}")
    print(f"  Avg Precision@K: {avg_precision:.4f}")
    print(f"  Success Rate: {success_rate:.2%}")
    print(f"{'=' * 60}")

    # Save results
    results_path = Path(__file__).parent / "retrieval_eval_results.json"
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Results saved to: {results_path}")

    return summary


if __name__ == "__main__":
    idx_path = sys.argv[1] if len(sys.argv) > 1 else None
    evaluate_retrieval(idx_path)
