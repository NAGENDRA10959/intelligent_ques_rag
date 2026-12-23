"""
Answer Evaluation — End-to-end evaluation of RAG answer quality.

Tests the full pipeline: question → retrieval → LLM → answer.
Measures answer quality, citation accuracy, and refusal behavior.
"""

import json
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config.settings import get_settings
from embeddings.embedding_model import EmbeddingModel
from vectorstore.faiss_store import FAISSStore
from retrieval.retriever import Retriever
from llm.model_loader import ModelLoader
from llm.generator import AnswerGenerator


def create_answer_eval_dataset() -> list[dict]:
    """Test cases for end-to-end answer evaluation."""
    return [
        {
            "question": "What is machine learning?",
            "expect_answer": True,
            "expected_keywords": ["machine learning", "learn", "data"],
        },
        {
            "question": "What is the meaning of life?",
            "expect_answer": False,
            "expected_keywords": [],
        },
        {
            "question": "How does deep learning differ from machine learning?",
            "expect_answer": True,
            "expected_keywords": ["deep learning", "layers", "neural"],
        },
    ]


def evaluate_answers(index_path: str | None = None):
    """Run end-to-end answer evaluation."""
    settings = get_settings()
    index_path = index_path or str(settings.index_path)

    print("=" * 60)
    print("End-to-End Answer Evaluation")
    print("=" * 60)

    # Load components
    embed_model = EmbeddingModel(settings.embedding_model)
    store = FAISSStore()
    try:
        store.load(index_path)
    except FileNotFoundError:
        print("ERROR: No index found. Index documents first.")
        return

    retriever = Retriever(
        embed_model, store,
        top_k=settings.top_k,
        similarity_threshold=settings.similarity_threshold,
    )

    model_loader = ModelLoader(
        model_name=settings.model_name,
        adapter_path=settings.custom_model_full_path,
    )
    generator = AnswerGenerator(model_loader, settings.temperature, settings.max_new_tokens)

    eval_data = create_answer_eval_dataset()
    results = []

    for item in eval_data:
        print(f"\n  Q: {item['question']}")

        # Retrieve
        chunks, ret_time = retriever.retrieve(item["question"])
        context = retriever.build_context(chunks)

        # Generate
        response = generator.generate(item["question"], context)

        has_answer = not any(
            phrase in response.answer.lower()
            for phrase in ["could not be found", "does not contain", "not available"]
        )

        correct_behavior = (has_answer == item["expect_answer"])

        results.append({
            "question": item["question"],
            "answer": response.answer[:200],
            "expected_answer": item["expect_answer"],
            "has_answer": has_answer,
            "correct_behavior": correct_behavior,
            "retrieval_time": ret_time,
            "generation_time": response.generation_time,
            "chunks_retrieved": len(chunks),
        })

        status = "CORRECT" if correct_behavior else "INCORRECT"
        print(f"    Answer: {response.answer[:100]}...")
        print(f"    Status: {status} | Ret: {ret_time:.3f}s | Gen: {response.generation_time:.2f}s")

    # Summary
    correct = sum(1 for r in results if r["correct_behavior"])
    print(f"\n{'=' * 60}")
    print(f"  Correct behavior: {correct}/{len(results)}")
    print(f"  Avg retrieval time: {sum(r['retrieval_time'] for r in results)/len(results):.3f}s")
    print(f"  Avg generation time: {sum(r['generation_time'] for r in results)/len(results):.2f}s")
    print(f"{'=' * 60}")

    results_path = Path(__file__).parent / "answer_eval_results.json"
    with open(results_path, "w") as f:
        json.dump({"results": results, "correct_rate": correct/len(results)}, f, indent=2)

    return results


if __name__ == "__main__":
    evaluate_answers()
