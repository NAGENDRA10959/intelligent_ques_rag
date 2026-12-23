"""Tests for the LLM (basic loading and generation)."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from llm.model_loader import ModelLoader
from llm.generator import AnswerGenerator
from llm.prompt import build_prompt, build_chat_messages


class TestPromptBuilder:
    """Test prompt construction."""

    def test_basic_prompt(self):
        """Test basic prompt construction."""
        prompt = build_prompt(
            question="What is ML?",
            context="Machine learning is a subset of AI.",
        )
        assert "What is ML?" in prompt
        assert "Machine learning" in prompt
        assert "document question-answering" in prompt.lower()

    def test_prompt_with_history(self):
        """Test prompt with conversation history."""
        history = [
            {"question": "What is AI?", "answer": "AI is artificial intelligence."},
        ]
        prompt = build_prompt(
            question="What are its applications?",
            context="AI is used in healthcare and finance.",
            conversation_history=history,
        )
        assert "What is AI?" in prompt
        assert "What are its applications?" in prompt

    def test_prompt_no_context(self):
        """Test prompt when no context is found."""
        prompt = build_prompt(question="What is X?", context="")
        assert "No relevant context" in prompt

    def test_chat_messages_format(self):
        """Test chat message format."""
        messages = build_chat_messages(
            question="What is ML?",
            context="ML is machine learning.",
        )
        assert len(messages) >= 2
        assert messages[0]["role"] == "system"
        assert messages[-1]["role"] == "user"
        assert "What is ML?" in messages[-1]["content"]


class TestModelLoader:
    """Test model loader (without actually loading the model for speed)."""

    def test_init(self):
        """Test model loader initialization."""
        loader = ModelLoader(
            model_name="HuggingFaceTB/SmolLM2-360M-Instruct",
            adapter_path="models/custom_rag_model",
        )
        assert not loader.is_loaded()

    def test_missing_adapter_detected(self):
        """Test that missing adapter is detected."""
        loader = ModelLoader(
            model_name="HuggingFaceTB/SmolLM2-360M-Instruct",
            adapter_path="nonexistent/path",
        )
        assert not loader.has_adapter()
