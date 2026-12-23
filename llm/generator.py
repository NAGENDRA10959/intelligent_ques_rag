"""
Answer Generator — Generates answers using the custom fine-tuned LLM.

Takes formatted prompts with retrieved context and produces
grounded answers with timing information.
"""

import logging
import time
from dataclasses import dataclass

import torch

from llm.model_loader import ModelLoader
from llm.prompt import build_chat_messages

logger = logging.getLogger(__name__)


@dataclass
class GeneratedAnswer:
    """Structured response from the LLM."""
    answer: str
    generation_time: float  # seconds
    tokens_generated: int
    model_name: str
    has_adapter: bool


class AnswerGenerator:
    """
    Generates answers using the loaded LLM with retrieved context.

    Uses chat template formatting for instruction-tuned models.
    """

    def __init__(
        self,
        model_loader: ModelLoader,
        temperature: float = 0.7,
        max_new_tokens: int = 256,
    ):
        self.model_loader = model_loader
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def generate(
        self,
        question: str,
        context: str,
        conversation_history: list[dict] | None = None,
    ) -> GeneratedAnswer:
        """
        Generate an answer for the question using retrieved context.

        Args:
            question: The user's question.
            context: Formatted context from retrieved chunks.
            conversation_history: Optional previous Q&A pairs.

        Returns:
            GeneratedAnswer with the response and metadata.
        """
        model, tokenizer = self.model_loader.load()

        # Build chat messages
        messages = build_chat_messages(
            question=question,
            context=context,
            conversation_history=conversation_history,
        )

        # Apply chat template
        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        except Exception:
            # Fallback: simple concatenation if chat template fails
            from llm.prompt import build_prompt
            prompt_text = build_prompt(question, context, conversation_history)

        # Tokenize
        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        )

        input_length = inputs["input_ids"].shape[1]

        # Generate
        start = time.time()

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature if self.temperature > 0 else 1.0,
                do_sample=self.temperature > 0,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=tokenizer.pad_token_id,
            )

        generation_time = time.time() - start

        # Decode only the generated tokens (not the prompt)
        generated_ids = outputs[0][input_length:]
        answer = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

        tokens_generated = len(generated_ids)

        logger.info(
            f"Generated {tokens_generated} tokens in {generation_time:.2f}s "
            f"({tokens_generated/generation_time:.1f} tokens/sec)"
        )

        return GeneratedAnswer(
            answer=answer,
            generation_time=generation_time,
            tokens_generated=tokens_generated,
            model_name=self.model_loader.model_name,
            has_adapter=self.model_loader.has_adapter(),
        )
