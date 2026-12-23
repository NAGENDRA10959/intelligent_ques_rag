"""
Model Loader — Loads the base LLM and optional LoRA adapter.

Handles:
- Loading from HuggingFace Hub (base model)
- Merging LoRA adapter if fine-tuned model is available
- CPU-optimized loading
- Graceful fallback to base model if adapter not found
"""

import logging
import time
from pathlib import Path
from typing import Optional

import torch

logger = logging.getLogger(__name__)


class ModelLoader:
    """
    Loads the LLM for inference, with optional LoRA adapter merging.

    Priority:
    1. Base model + LoRA adapter (if adapter path exists)
    2. Base model only (with warning)
    """

    def __init__(
        self,
        model_name: str = "HuggingFaceTB/SmolLM2-360M-Instruct",
        adapter_path: str | Path | None = None,
    ):
        self.model_name = model_name
        self.adapter_path = Path(adapter_path) if adapter_path else None
        self._model = None
        self._tokenizer = None

    def load(self):
        """
        Load the model and tokenizer.

        Returns:
            Tuple of (model, tokenizer).
        """
        if self._model is not None:
            return self._model, self._tokenizer

        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info(f"Loading base model: {self.model_name}")
        start = time.time()

        # Load tokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )

        # Ensure pad token is set
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        # Load base model (CPU, float32 for compatibility)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.float32,
            device_map="cpu",
            trust_remote_code=True,
        )

        base_time = time.time() - start
        logger.info(f"Base model loaded in {base_time:.1f}s")

        # Try to load LoRA adapter
        if self.adapter_path and self.adapter_path.exists():
            try:
                logger.info(f"Loading LoRA adapter from: {self.adapter_path}")
                adapter_start = time.time()

                from peft import PeftModel
                self._model = PeftModel.from_pretrained(
                    self._model,
                    str(self.adapter_path),
                )
                # Merge adapter for faster inference
                self._model = self._model.merge_and_unload()

                adapter_time = time.time() - adapter_start
                logger.info(f"LoRA adapter merged in {adapter_time:.1f}s")

            except Exception as e:
                logger.warning(
                    f"Failed to load LoRA adapter: {e}. "
                    f"Using base model only."
                )
        elif self.adapter_path:
            logger.warning(
                f"Adapter path not found: {self.adapter_path}. "
                f"Using base model only. Run training first."
            )

        self._model.eval()  # Set to evaluation mode

        total_time = time.time() - start
        param_count = sum(p.numel() for p in self._model.parameters())
        logger.info(
            f"Model ready: {param_count/1e6:.1f}M params, "
            f"loaded in {total_time:.1f}s"
        )

        return self._model, self._tokenizer

    @property
    def model(self):
        """Get the loaded model (loads if needed)."""
        if self._model is None:
            self.load()
        return self._model

    @property
    def tokenizer(self):
        """Get the loaded tokenizer (loads if needed)."""
        if self._tokenizer is None:
            self.load()
        return self._tokenizer

    def is_loaded(self) -> bool:
        """Check if model is loaded."""
        return self._model is not None

    def has_adapter(self) -> bool:
        """Check if a LoRA adapter was loaded."""
        if self.adapter_path and self.adapter_path.exists():
            return True
        return False
