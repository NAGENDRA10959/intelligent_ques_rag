"""
Model Evaluation — Evaluates the fine-tuned model on the test set.

Measures:
- ROUGE-L score for answer quality
- Refusal accuracy (correctly saying "I don't know" for unanswerable questions)
- Answer relevance (basic length and keyword overlap)
- Generation speed
"""

import json
import time
import logging
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
ADAPTER_PATH = Path(__file__).parent.parent / "models" / "custom_rag_model"
DATASET_DIR = Path(__file__).parent / "dataset"
RESULTS_PATH = Path(__file__).parent / "evaluation_results.json"


def load_model(use_adapter: bool = True):
    """Load the model with or without the fine-tuned adapter."""
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
        device_map="cpu",
        trust_remote_code=True,
    )

    if use_adapter and ADAPTER_PATH.exists():
        print(f"Loading LoRA adapter from: {ADAPTER_PATH}")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ADAPTER_PATH))
        model = model.merge_and_unload()
        print("Adapter merged successfully")
    elif use_adapter:
        print(f"WARNING: Adapter not found at {ADAPTER_PATH}, using base model")

    model.eval()
    return model, tokenizer


def generate_answer(model, tokenizer, example: dict, max_new_tokens: int = 128) -> tuple[str, float]:
    """Generate an answer for a single example."""
    messages = [
        {"role": "system", "content": example["instruction"]},
        {"role": "user", "content": f"Context: {example['context']}\n\nQuestion: {example['question']}"},
    ]

    try:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        prompt = f"{example['instruction']}\n\nContext: {example['context']}\n\nQuestion: {example['question']}\n\nAnswer:"

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    input_length = inputs["input_ids"].shape[1]

    start = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.1,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    gen_time = time.time() - start

    generated_ids = outputs[0][input_length:]
    answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    return answer, gen_time


def compute_rouge_l(prediction: str, reference: str) -> float:
    """Compute ROUGE-L F1 score between prediction and reference."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        scores = scorer.score(reference, prediction)
        return scores["rougeL"].fmeasure
    except Exception:
        # Simple fallback: word overlap
        pred_words = set(prediction.lower().split())
        ref_words = set(reference.lower().split())
        if not ref_words:
            return 0.0
        overlap = pred_words & ref_words
        precision = len(overlap) / max(len(pred_words), 1)
        recall = len(overlap) / max(len(ref_words), 1)
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)


def is_refusal(text: str) -> bool:
    """Check if the answer is a refusal (doesn't contain info)."""
    refusal_phrases = [
        "does not contain",
        "not available",
        "cannot be found",
        "not mentioned",
        "no information",
        "not provided",
        "not present",
        "i don't have",
        "unable to find",
        "not enough information",
    ]
    text_lower = text.lower()
    return any(phrase in text_lower for phrase in refusal_phrases)


def evaluate(max_examples: int = 50):
    """Run evaluation on the test set."""
    print("=" * 60)
    print("Model Evaluation")
    print("=" * 60)

    test_path = DATASET_DIR / "test.jsonl"
    if not test_path.exists():
        print(f"ERROR: Test data not found at {test_path}")
        sys.exit(1)

    # Load test examples
    examples = []
    with open(test_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                examples.append(json.loads(line))

    # Limit examples for speed
    if max_examples and len(examples) > max_examples:
        examples = examples[:max_examples]

    print(f"\nEvaluating on {len(examples)} test examples")

    # Load fine-tuned model
    model, tokenizer = load_model(use_adapter=True)

    # Evaluate
    results = {
        "rouge_l_scores": [],
        "generation_times": [],
        "correct_refusals": 0,
        "total_refusals_expected": 0,
        "incorrect_refusals": 0,
        "total_answerable": 0,
        "examples": [],
    }

    for i, example in enumerate(examples):
        expected_is_refusal = is_refusal(example["answer"])
        predicted_answer, gen_time = generate_answer(model, tokenizer, example)
        predicted_is_refusal = is_refusal(predicted_answer)

        # ROUGE-L
        rouge_l = compute_rouge_l(predicted_answer, example["answer"])
        results["rouge_l_scores"].append(rouge_l)
        results["generation_times"].append(gen_time)

        # Refusal tracking
        if expected_is_refusal:
            results["total_refusals_expected"] += 1
            if predicted_is_refusal:
                results["correct_refusals"] += 1
        else:
            results["total_answerable"] += 1
            if predicted_is_refusal:
                results["incorrect_refusals"] += 1

        # Store example details
        results["examples"].append({
            "question": example["question"],
            "expected": example["answer"][:200],
            "predicted": predicted_answer[:200],
            "rouge_l": round(rouge_l, 4),
            "gen_time": round(gen_time, 3),
            "expected_refusal": expected_is_refusal,
            "predicted_refusal": predicted_is_refusal,
        })

        if (i + 1) % 10 == 0:
            avg_rouge = sum(results["rouge_l_scores"]) / len(results["rouge_l_scores"])
            print(f"  Progress: {i+1}/{len(examples)} | Avg ROUGE-L: {avg_rouge:.4f}")

    # Compute summary metrics
    avg_rouge_l = sum(results["rouge_l_scores"]) / max(len(results["rouge_l_scores"]), 1)
    avg_gen_time = sum(results["generation_times"]) / max(len(results["generation_times"]), 1)

    refusal_accuracy = (
        results["correct_refusals"] / max(results["total_refusals_expected"], 1)
    )
    false_refusal_rate = (
        results["incorrect_refusals"] / max(results["total_answerable"], 1)
    )

    summary = {
        "total_examples": len(examples),
        "avg_rouge_l": round(avg_rouge_l, 4),
        "avg_generation_time_sec": round(avg_gen_time, 3),
        "refusal_accuracy": round(refusal_accuracy, 4),
        "false_refusal_rate": round(false_refusal_rate, 4),
        "total_refusals_expected": results["total_refusals_expected"],
        "correct_refusals": results["correct_refusals"],
        "total_answerable": results["total_answerable"],
        "incorrect_refusals": results["incorrect_refusals"],
    }

    # Save results
    output = {"summary": summary, "examples": results["examples"]}
    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    # Print results
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print(f"  Total examples evaluated: {summary['total_examples']}")
    print(f"  Average ROUGE-L:          {summary['avg_rouge_l']:.4f}")
    print(f"  Average generation time:  {summary['avg_generation_time_sec']:.3f}s")
    print(f"  Refusal accuracy:         {summary['refusal_accuracy']:.2%}")
    print(f"    (Correctly refused {summary['correct_refusals']}/{summary['total_refusals_expected']})")
    print(f"  False refusal rate:       {summary['false_refusal_rate']:.2%}")
    print(f"    (Incorrectly refused {summary['incorrect_refusals']}/{summary['total_answerable']})")
    print(f"\n  Results saved to: {RESULTS_PATH}")
    print("=" * 60)

    return summary


if __name__ == "__main__":
    max_ex = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    evaluate(max_examples=max_ex)
