"""
Inference Test — Interactive testing of the fine-tuned model.

Allows manually testing question+context pairs to assess model quality.
"""

import sys
import torch
from pathlib import Path

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
ADAPTER_PATH = Path(__file__).parent.parent / "models" / "custom_rag_model"


def load_model():
    """Load the fine-tuned model."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading model: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.float32, device_map="cpu", trust_remote_code=True
    )

    if ADAPTER_PATH.exists():
        print(f"Loading LoRA adapter from: {ADAPTER_PATH}")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(ADAPTER_PATH))
        model = model.merge_and_unload()
        print("Adapter merged.")
    else:
        print("No adapter found, using base model.")

    model.eval()
    return model, tokenizer


def test_example(model, tokenizer, context: str, question: str):
    """Test a single example."""
    messages = [
        {"role": "system", "content": "Answer the question using only the provided context. If the answer cannot be found in the context, say so."},
        {"role": "user", "content": f"Context: {context}\n\nQuestion: {question}"},
    ]

    try:
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        prompt = f"Context: {context}\n\nQuestion: {question}\n\nAnswer:"

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    input_length = inputs["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model.generate(
            **inputs, max_new_tokens=128, temperature=0.1, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    answer = tokenizer.decode(outputs[0][input_length:], skip_special_tokens=True).strip()
    return answer


def main():
    model, tokenizer = load_model()

    # Pre-defined test cases
    test_cases = [
        {
            "context": "RAG combines information retrieval with text generation. It first retrieves relevant documents and then uses them as context for generating answers.",
            "question": "What is RAG?",
        },
        {
            "context": "Python is a programming language known for readability. It supports multiple paradigms.",
            "question": "Who created Python?",
        },
        {
            "context": "FAISS is a library for efficient similarity search developed by Meta AI. It supports both CPU and GPU computation.",
            "question": "What is FAISS used for?",
        },
    ]

    print("\n" + "=" * 60)
    print("Inference Test")
    print("=" * 60)

    for i, tc in enumerate(test_cases, 1):
        print(f"\n--- Test {i} ---")
        print(f"Context: {tc['context'][:100]}...")
        print(f"Question: {tc['question']}")
        answer = test_example(model, tokenizer, tc["context"], tc["question"])
        print(f"Answer: {answer}")

    # Interactive mode
    print("\n--- Interactive Mode (type 'quit' to exit) ---")
    while True:
        context = input("\nContext: ").strip()
        if context.lower() == "quit":
            break
        question = input("Question: ").strip()
        if question.lower() == "quit":
            break

        answer = test_example(model, tokenizer, context, question)
        print(f"Answer: {answer}")


if __name__ == "__main__":
    main()
