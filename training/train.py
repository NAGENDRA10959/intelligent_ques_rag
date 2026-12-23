"""
Training Script — Fine-tunes SmolLM2-360M-Instruct with LoRA on our QA dataset.

Uses PEFT (Parameter-Efficient Fine-Tuning) with LoRA to train only a small
number of additional parameters, making training feasible on CPU.

The base model weights are frozen; only LoRA adapter weights are trained.
The adapter is saved separately and can be loaded on top of any compatible base model.
"""

import json
import time
import logging
import sys
from pathlib import Path
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, TaskType

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# ============================================================================
# Configuration
# ============================================================================

MODEL_NAME = "HuggingFaceTB/SmolLM2-360M-Instruct"
OUTPUT_DIR = Path(__file__).parent.parent / "models" / "custom_rag_model"
DATASET_DIR = Path(__file__).parent / "dataset"
CHECKPOINT_DIR = Path(__file__).parent / "checkpoints"
LOG_DIR = Path(__file__).parent / "logs"

# LoRA configuration
LORA_R = 16          # Rank of the decomposition matrices
LORA_ALPHA = 32      # Scaling factor (alpha/r = scaling)
LORA_DROPOUT = 0.05  # Dropout for regularization
LORA_TARGET_MODULES = ["q_proj", "v_proj"]  # Which layers to apply LoRA to

# Training configuration
NUM_EPOCHS = 3
LEARNING_RATE = 2e-4
BATCH_SIZE = 1                   # Small batch for CPU memory
GRADIENT_ACCUMULATION_STEPS = 8  # Effective batch size = 1 * 8 = 8
WARMUP_STEPS = 30
MAX_SEQ_LENGTH = 512             # Max tokens per example
WEIGHT_DECAY = 0.01
LOGGING_STEPS = 10
SAVE_STEPS = 100


# ============================================================================
# Dataset
# ============================================================================

class QADataset(Dataset):
    """PyTorch dataset for QA fine-tuning examples."""

    def __init__(self, file_path: str | Path, tokenizer, max_length: int = 512):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))

        logger.info(f"Loaded {len(self.examples)} examples from {file_path}")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        example = self.examples[idx]

        # Format as chat messages
        messages = [
            {
                "role": "system",
                "content": example["instruction"],
            },
            {
                "role": "user",
                "content": f"Context: {example['context']}\n\nQuestion: {example['question']}",
            },
            {
                "role": "assistant",
                "content": example["answer"],
            },
        ]

        # Apply chat template
        try:
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
        except Exception:
            # Fallback formatting
            text = (
                f"{example['instruction']}\n\n"
                f"Context: {example['context']}\n\n"
                f"Question: {example['question']}\n\n"
                f"Answer: {example['answer']}"
            )

        # Tokenize
        encodings = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = encodings["input_ids"].squeeze()
        attention_mask = encodings["attention_mask"].squeeze()

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids.clone(),  # For causal LM, labels = input_ids
        }


# ============================================================================
# Training
# ============================================================================

def train():
    """Run the full training pipeline."""
    print("=" * 60)
    print("LoRA Fine-Tuning: SmolLM2-360M-Instruct")
    print("=" * 60)

    # Check dataset exists
    train_path = DATASET_DIR / "train.jsonl"
    val_path = DATASET_DIR / "validation.jsonl"

    if not train_path.exists():
        print(f"ERROR: Training data not found at {train_path}")
        print("Run 'python training/prepare_dataset.py' first.")
        sys.exit(1)

    # Create output directories
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    # --- Step 1: Load tokenizer ---
    print(f"\n[1/6] Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Step 2: Load base model ---
    print(f"[2/6] Loading base model: {MODEL_NAME}")
    start_time = time.time()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,  # CPU requires float32
        device_map="cpu",
        trust_remote_code=True,
    )

    load_time = time.time() - start_time
    param_count = sum(p.numel() for p in model.parameters())
    print(f"  Model loaded in {load_time:.1f}s ({param_count/1e6:.1f}M parameters)")

    # --- Step 3: Configure LoRA ---
    print(f"[3/6] Configuring LoRA (r={LORA_R}, alpha={LORA_ALPHA})")

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=LORA_TARGET_MODULES,
        bias="none",
    )

    model = get_peft_model(model, lora_config)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Trainable parameters: {trainable_params:,} / {total_params:,} "
          f"({trainable_params/total_params*100:.2f}%)")

    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()

    # --- Step 4: Load datasets ---
    print(f"[4/6] Loading datasets")

    train_dataset = QADataset(train_path, tokenizer, max_length=MAX_SEQ_LENGTH)
    val_dataset = QADataset(val_path, tokenizer, max_length=MAX_SEQ_LENGTH) if val_path.exists() else None

    print(f"  Train: {len(train_dataset)} examples")
    if val_dataset:
        print(f"  Validation: {len(val_dataset)} examples")

    # --- Step 5: Training ---
    print(f"[5/6] Starting training ({NUM_EPOCHS} epochs)")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"  Effective batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS}")
    print(f"  Learning rate: {LEARNING_RATE}")
    print(f"  Max sequence length: {MAX_SEQ_LENGTH}")
    print(f"  This will take approximately 30-60 minutes on CPU...")

    training_args = TrainingArguments(
        output_dir=str(CHECKPOINT_DIR),
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_STEPS,
        logging_steps=LOGGING_STEPS,
        save_steps=SAVE_STEPS,
        save_total_limit=2,
        eval_strategy="steps" if val_dataset else "no",
        eval_steps=SAVE_STEPS if val_dataset else None,
        fp16=False,  # CPU doesn't support fp16 training
        bf16=False,
        report_to="none",  # No external logging
        dataloader_pin_memory=False,  # CPU training
        remove_unused_columns=False,
        gradient_checkpointing=True,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )

    train_start = time.time()
    train_result = trainer.train()
    train_time = time.time() - train_start

    print(f"\n  Training completed in {train_time/60:.1f} minutes")
    print(f"  Training loss: {train_result.training_loss:.4f}")

    # --- Step 6: Save model ---
    print(f"[6/6] Saving LoRA adapter to {OUTPUT_DIR}")

    # Save LoRA adapter (NOT the full model)
    model.save_pretrained(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    # Save training config and metrics
    training_info = {
        "base_model": MODEL_NAME,
        "lora_config": {
            "r": LORA_R,
            "alpha": LORA_ALPHA,
            "dropout": LORA_DROPOUT,
            "target_modules": LORA_TARGET_MODULES,
        },
        "training_config": {
            "epochs": NUM_EPOCHS,
            "batch_size": BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "effective_batch_size": BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
            "learning_rate": LEARNING_RATE,
            "max_seq_length": MAX_SEQ_LENGTH,
            "weight_decay": WEIGHT_DECAY,
            "warmup_steps": WARMUP_STEPS,
        },
        "results": {
            "training_loss": train_result.training_loss,
            "training_time_minutes": round(train_time / 60, 1),
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "trainable_percentage": round(trainable_params / total_params * 100, 2),
        },
        "dataset": {
            "train_examples": len(train_dataset),
            "val_examples": len(val_dataset) if val_dataset else 0,
        },
    }

    config_path = OUTPUT_DIR / "training_info.json"
    with open(config_path, "w") as f:
        json.dump(training_info, f, indent=2)

    print(f"\n  Training info saved to {config_path}")
    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"  Adapter saved to: {OUTPUT_DIR}")
    print(f"  Training time: {train_time/60:.1f} minutes")
    print(f"  Final loss: {train_result.training_loss:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    train()
