# Training Pipeline

## Overview

This directory contains the complete training pipeline for fine-tuning the SmolLM2-360M-Instruct model using LoRA (Low-Rank Adaptation) for document question-answering.

## What Fine-Tuning Does vs RAG

### Fine-Tuning (This Pipeline)
- Teaches the model HOW to answer: instruction following, answer style, refusal behavior
- Model learns to use provided context, not memorize facts
- Trains on our custom QA dataset
- Produces a LoRA adapter (~2MB) that modifies model behavior

### RAG (Main Application)
- Provides WHAT to answer from: uploaded PDF documents
- Retrieved chunks are injected at inference time
- No training needed — works with any document

## Files

| File | Purpose |
|------|---------|
| `prepare_dataset.py` | Generates and validates the training dataset |
| `train.py` | LoRA fine-tuning script |
| `evaluate.py` | Evaluates the fine-tuned model on test data |
| `inference_test.py` | Interactive testing of the model |
| `dataset/train.jsonl` | 800 training examples |
| `dataset/validation.jsonl` | 100 validation examples |
| `dataset/test.jsonl` | 100 test examples |

## Usage

```bash
# Step 1: Generate dataset
python training/prepare_dataset.py

# Step 2: Fine-tune the model (takes ~30-60 min on CPU)
python training/train.py

# Step 3: Evaluate
python training/evaluate.py

# Step 4: Interactive test
python training/inference_test.py
```

## Dataset

- **800 training** + **100 validation** + **100 test** examples
- Categories: Direct QA (~40%), Inference (~20%), Unanswerable (~28%), Concise (~10%)
- Domains: AI/ML, Software Engineering, Science
- Format: JSONL with instruction, context, question, answer fields

## LoRA Configuration

| Parameter | Value |
|-----------|-------|
| Rank (r) | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Target Modules | q_proj, v_proj |
| Trainable Params | ~0.5% of total |
