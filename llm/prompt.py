"""
Prompt Builder — Constructs prompts for the document Q&A LLM.

Handles system instructions, context formatting, conversation history,
and the structured prompt template.
"""

import logging

from vectorstore.base import SearchResult

logger = logging.getLogger(__name__)

# System prompt that instructs the model on its role and behavior
SYSTEM_PROMPT = """You are a document question-answering assistant.

Rules:
1. Answer using ONLY the supplied context below.
2. Do NOT invent facts or use outside knowledge.
3. If the answer is NOT present in the context, say: "The answer could not be found in the uploaded documents."
4. Keep your answer clear, concise, and well-structured.
5. When possible, reference which source document and page the information came from.
6. If the context contains contradictory information, acknowledge it."""


def build_prompt(
    question: str,
    context: str,
    conversation_history: list[dict] | None = None,
) -> str:
    """
    Build a complete prompt for the LLM.

    Args:
        question: The user's current question.
        context: Formatted retrieved context from the retriever.
        conversation_history: Optional list of previous Q&A pairs,
            each dict with 'question' and 'answer' keys.

    Returns:
        Complete prompt string for the LLM.
    """
    parts = [SYSTEM_PROMPT]

    # Add conversation history for follow-up questions
    if conversation_history:
        history_text = "\n\nPrevious conversation:\n"
        for turn in conversation_history[-3:]:  # Keep last 3 turns
            history_text += f"User: {turn['question']}\n"
            history_text += f"Assistant: {turn['answer']}\n"
        parts.append(history_text)

    # Add retrieved context
    if context:
        parts.append(f"\nContext from uploaded documents:\n{context}")
    else:
        parts.append(
            "\nNo relevant context was found in the uploaded documents."
        )

    # Add the current question
    parts.append(f"\nQuestion: {question}")
    parts.append("\nAnswer:")

    return "\n".join(parts)


def build_chat_messages(
    question: str,
    context: str,
    conversation_history: list[dict] | None = None,
) -> list[dict]:
    """
    Build chat-format messages for models that use chat templates.

    Args:
        question: The user's current question.
        context: Formatted retrieved context.
        conversation_history: Optional previous Q&A pairs.

    Returns:
        List of message dicts with 'role' and 'content' keys.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Add conversation history
    if conversation_history:
        for turn in conversation_history[-3:]:
            messages.append({"role": "user", "content": turn["question"]})
            messages.append({"role": "assistant", "content": turn["answer"]})

    # Build current user message with context
    user_content = ""
    if context:
        user_content += f"Context from uploaded documents:\n{context}\n\n"
    else:
        user_content += "No relevant context was found in the uploaded documents.\n\n"

    user_content += f"Question: {question}"

    messages.append({"role": "user", "content": user_content})

    return messages
