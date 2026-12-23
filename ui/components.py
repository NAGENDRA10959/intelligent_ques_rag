"""
UI Components — Reusable Streamlit components for the Document Q&A interface.

Provides clean display components for:
- Citation cards
- Context expanders
- Dashboard metrics
- Chat messages
"""

import streamlit as st
from vectorstore.base import SearchResult
from llm.generator import GeneratedAnswer


def display_citations(results: list[SearchResult]):
    """Display source citations in a clean format."""
    if not results:
        return

    st.markdown("**Sources:**")
    for i, r in enumerate(results, 1):
        pages = ", ".join(str(p) for p in r.page_numbers)
        score_pct = f"{r.similarity_score:.0%}"

        col1, col2, col3 = st.columns([3, 2, 1])
        with col1:
            st.markdown(f"**Source {i}:** {r.document_name}")
        with col2:
            st.markdown(f"Page(s): {pages}")
        with col3:
            st.markdown(f"Score: {score_pct}")


def display_context_expander(results: list[SearchResult]):
    """Display retrieved context in an expandable section."""
    if not results:
        return

    with st.expander(f"Retrieved Context ({len(results)} chunks)", expanded=False):
        for i, r in enumerate(results, 1):
            pages = ", ".join(str(p) for p in r.page_numbers)
            st.markdown(
                f"**[Source {i}]** {r.document_name} | "
                f"Page(s): {pages} | "
                f"Similarity: {r.similarity_score:.3f}"
            )
            st.text(r.text[:500] + ("..." if len(r.text) > 500 else ""))
            if i < len(results):
                st.divider()


def display_dashboard(stats: dict, settings_dict: dict):
    """Display the information dashboard in the sidebar."""
    st.sidebar.markdown("### Dashboard")

    col1, col2 = st.sidebar.columns(2)
    with col1:
        st.metric("Documents", stats.get("total_documents", 0))
        st.metric("Chunks", stats.get("total_chunks", 0))
    with col2:
        st.metric("Pages", stats.get("total_pages", 0))
        st.metric("Vectors", stats.get("total_vectors", 0))

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Current Configuration:**")
    st.sidebar.markdown(f"- **LLM:** `{settings_dict.get('model_name', 'N/A')}`")
    st.sidebar.markdown(f"- **Embeddings:** `{settings_dict.get('embedding_model', 'N/A')}`")
    st.sidebar.markdown(f"- **Top-K:** {settings_dict.get('top_k', 5)}")
    st.sidebar.markdown(f"- **Chunk Size:** {settings_dict.get('chunk_size', 600)}")


def display_answer(answer: GeneratedAnswer, results: list[SearchResult]):
    """Display the complete answer with citations and context."""
    # Answer text
    st.markdown(answer.answer)

    # Performance info
    st.caption(
        f"Generated in {answer.generation_time:.2f}s | "
        f"{answer.tokens_generated} tokens | "
        f"Model: {answer.model_name} | "
        f"{'Fine-tuned' if answer.has_adapter else 'Base model'}"
    )

    # Citations
    if results:
        st.markdown("---")
        display_citations(results)
        display_context_expander(results)


def display_no_answer():
    """Display the no-answer response."""
    st.warning(
        "The answer could not be found in the uploaded documents. "
        "The retrieved context did not contain sufficient information "
        "to answer this question reliably."
    )


def display_no_documents():
    """Display message when no documents are uploaded."""
    st.info(
        "Upload one or more PDF documents using the sidebar to get started. "
        "You can then ask questions about the content of your documents."
    )
