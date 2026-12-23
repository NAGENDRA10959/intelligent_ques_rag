"""
Document Q&A Assistant — Main Streamlit Application

A RAG-based system that allows users to upload PDF documents and ask questions.
Uses a custom fine-tuned SmolLM2-360M-Instruct model with LoRA for answer generation.

Features:
- Multi-document PDF upload and processing
- FAISS vector search for relevant chunk retrieval
- Custom fine-tuned LLM for grounded answer generation
- Source citations with page numbers
- Conversation history for follow-up questions
- Configurable RAG parameters
"""

import sys
import time
import logging
from pathlib import Path

import streamlit as st

# Ensure project root is in path
PROJECT_ROOT = Path(__file__).parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings, Settings
from ingestion.pdf_loader import PDFLoader
from ingestion.chunker import TextChunker
from embeddings.embedding_model import EmbeddingModel
from vectorstore.faiss_store import FAISSStore
from retrieval.retriever import Retriever
from llm.model_loader import ModelLoader
from llm.generator import AnswerGenerator
from ui.components import (
    display_answer,
    display_no_answer,
    display_no_documents,
    display_dashboard,
    display_citations,
    display_context_expander,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ============================================================================
# Page Configuration
# ============================================================================

st.set_page_config(
    page_title="Document Q&A Assistant",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# Custom CSS for professional look
# ============================================================================

st.markdown("""
<style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        max-width: 1200px;
    }

    /* Chat messages */
    .stChatMessage {
        border-radius: 12px;
    }

    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        width: 340px;
    }

    /* Metric styling */
    [data-testid="stMetricValue"] {
        font-size: 1.4rem;
    }

    /* Header */
    .app-header {
        text-align: center;
        padding: 1rem 0;
        margin-bottom: 1rem;
    }

    .app-header h1 {
        font-size: 1.8rem;
        margin-bottom: 0.3rem;
    }

    .app-header p {
        color: #888;
        font-size: 0.95rem;
    }

    /* Status badges */
    .status-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 500;
    }
    .status-ready { background-color: #d4edda; color: #155724; }
    .status-loading { background-color: #fff3cd; color: #856404; }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# Session State Initialization
# ============================================================================

def init_session_state():
    """Initialize Streamlit session state variables."""
    defaults = {
        "messages": [],            # Chat history for display
        "conversation_history": [], # Q&A pairs for context
        "documents": [],           # List of loaded DocumentInfo
        "vector_store": None,      # FAISSStore instance
        "embedding_model": None,   # EmbeddingModel instance
        "model_loader": None,      # ModelLoader instance
        "generator": None,         # AnswerGenerator instance
        "retriever": None,         # Retriever instance
        "total_chunks": 0,
        "total_pages": 0,
        "processing": False,
        "settings_changed": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ============================================================================
# Component Initialization (cached)
# ============================================================================

@st.cache_resource
def load_embedding_model(model_name: str) -> EmbeddingModel:
    """Load embedding model (cached across sessions)."""
    return EmbeddingModel(model_name)


@st.cache_resource
def load_llm(model_name: str, adapter_path: str) -> ModelLoader:
    """Load LLM with adapter (cached across sessions)."""
    loader = ModelLoader(model_name=model_name, adapter_path=adapter_path)
    loader.load()  # Force load
    return loader


# ============================================================================
# Sidebar
# ============================================================================

def render_sidebar():
    """Render the sidebar with upload, settings, and dashboard."""
    settings = get_settings()

    st.sidebar.markdown("## 📄 Document Q&A Assistant")
    st.sidebar.markdown("---")

    # --- Document Upload ---
    st.sidebar.markdown("### Upload Documents")
    uploaded_files = st.sidebar.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
        help="Upload one or more PDF documents to query",
    )

    if uploaded_files:
        process_button = st.sidebar.button(
            "Process Documents",
            type="primary",
            use_container_width=True,
            key="process_btn",
        )
        if process_button:
            process_documents(uploaded_files, settings)

    st.sidebar.markdown("---")

    # --- Settings ---
    st.sidebar.markdown("### Settings")

    with st.sidebar.expander("RAG Configuration", expanded=False):
        top_k = st.number_input("Top K Results", min_value=1, max_value=20,
                                value=settings.top_k, key="top_k_input")
        chunk_size = st.number_input("Chunk Size (chars)", min_value=100, max_value=2000,
                                     value=settings.chunk_size, key="chunk_size_input")
        chunk_overlap = st.number_input("Chunk Overlap (chars)", min_value=0, max_value=500,
                                        value=settings.chunk_overlap, key="chunk_overlap_input")
        similarity_threshold = st.slider("Similarity Threshold", 0.0, 1.0,
                                         value=settings.similarity_threshold, step=0.05,
                                         key="threshold_input")
        temperature = st.slider("Temperature", 0.0, 1.5,
                                value=settings.temperature, step=0.1,
                                key="temp_input")

        # Update settings in session
        settings.top_k = top_k
        settings.chunk_size = chunk_size
        settings.chunk_overlap = chunk_overlap
        settings.similarity_threshold = similarity_threshold
        settings.temperature = temperature

    st.sidebar.markdown("---")

    # --- Dashboard ---
    stats = {
        "total_documents": len(st.session_state.documents),
        "total_pages": st.session_state.total_pages,
        "total_chunks": st.session_state.total_chunks,
        "total_vectors": (
            st.session_state.vector_store.count()
            if st.session_state.vector_store
            else 0
        ),
    }

    settings_dict = {
        "model_name": settings.model_name.split("/")[-1],
        "embedding_model": settings.embedding_model.split("/")[-1],
        "top_k": settings.top_k,
        "chunk_size": settings.chunk_size,
    }

    display_dashboard(stats, settings_dict)

    # Clear conversation button
    st.sidebar.markdown("---")
    if st.sidebar.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.conversation_history = []
        st.rerun()

    if st.sidebar.button("Clear All Data", use_container_width=True):
        st.session_state.messages = []
        st.session_state.conversation_history = []
        st.session_state.documents = []
        st.session_state.vector_store = None
        st.session_state.retriever = None
        st.session_state.total_chunks = 0
        st.session_state.total_pages = 0
        st.rerun()

    return settings


# ============================================================================
# Document Processing
# ============================================================================

def process_documents(uploaded_files, settings: Settings):
    """Process uploaded PDFs: extract, chunk, embed, index."""
    progress = st.sidebar.progress(0, text="Processing documents...")

    pdf_loader = PDFLoader()
    chunker = TextChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    # Load/create embedding model
    embed_model = load_embedding_model(settings.embedding_model)

    # Create new vector store
    vector_store = FAISSStore(dimension=embed_model.dimension)

    all_chunks = []
    all_docs = []
    total_pages = 0

    # Process each PDF
    for idx, uploaded_file in enumerate(uploaded_files):
        progress.progress(
            (idx) / len(uploaded_files),
            text=f"Processing {uploaded_file.name}..."
        )

        try:
            # Extract text
            doc_info = pdf_loader.load_from_bytes(
                uploaded_file.read(), uploaded_file.name
            )
            all_docs.append(doc_info)
            total_pages += doc_info.total_pages

            # Chunk
            chunks = chunker.chunk_document(doc_info)
            all_chunks.extend(chunks)

            logger.info(
                f"Processed {uploaded_file.name}: "
                f"{doc_info.total_pages} pages, {len(chunks)} chunks"
            )

        except Exception as e:
            st.sidebar.error(f"Error processing {uploaded_file.name}: {e}")
            logger.error(f"Failed to process {uploaded_file.name}: {e}")

    if not all_chunks:
        st.sidebar.error("No text could be extracted from the uploaded documents.")
        progress.empty()
        return

    # Generate embeddings
    progress.progress(0.7, text="Generating embeddings...")
    chunk_texts = [c.text for c in all_chunks]
    embeddings = embed_model.encode_batch(chunk_texts)

    # Index in FAISS
    progress.progress(0.9, text="Building index...")
    metadata = [
        {
            "chunk_id": c.chunk_id,
            "document_id": c.document_id,
            "document_name": c.document_name,
            "page_number": c.page_number,
            "page_numbers": c.page_numbers,
            "text": c.text,
        }
        for c in all_chunks
    ]
    vector_store.add(embeddings, metadata)

    # Save index
    try:
        vector_store.save(str(settings.index_path))
    except Exception as e:
        logger.warning(f"Could not save index: {e}")

    # Update session state
    st.session_state.documents = all_docs
    st.session_state.vector_store = vector_store
    st.session_state.total_chunks = len(all_chunks)
    st.session_state.total_pages = total_pages

    # Create retriever
    st.session_state.retriever = Retriever(
        embedding_model=embed_model,
        vector_store=vector_store,
        top_k=settings.top_k,
        similarity_threshold=settings.similarity_threshold,
    )

    # Update embedding model reference
    st.session_state.embedding_model = embed_model

    progress.progress(1.0, text="Done!")
    time.sleep(0.5)
    progress.empty()

    st.sidebar.success(
        f"Processed {len(all_docs)} document(s): "
        f"{total_pages} pages, {len(all_chunks)} chunks indexed"
    )


# ============================================================================
# Answer Generation
# ============================================================================

def generate_response(question: str, settings: Settings) -> tuple:
    """
    Generate a response for the user's question using the RAG pipeline.

    Returns:
        Tuple of (answer_text, search_results, generation_info)
    """
    retriever = st.session_state.retriever
    if retriever is None:
        return "Please upload documents first.", [], None

    # Update retriever settings
    retriever.top_k = settings.top_k
    retriever.similarity_threshold = settings.similarity_threshold

    # Retrieve relevant chunks
    results, retrieval_time = retriever.retrieve(question)

    if not results:
        return None, [], None  # No relevant context found

    # Build context
    context = retriever.build_context(results)

    # Load LLM (lazy, cached)
    if st.session_state.model_loader is None:
        with st.spinner("Loading language model (first time only)..."):
            st.session_state.model_loader = load_llm(
                settings.model_name,
                str(settings.custom_model_full_path),
            )

    if st.session_state.generator is None:
        st.session_state.generator = AnswerGenerator(
            model_loader=st.session_state.model_loader,
            temperature=settings.temperature,
            max_new_tokens=settings.max_new_tokens,
        )

    # Update temperature
    st.session_state.generator.temperature = settings.temperature

    # Generate answer
    answer = st.session_state.generator.generate(
        question=question,
        context=context,
        conversation_history=st.session_state.conversation_history[-3:],
    )

    return answer.answer, results, answer


# ============================================================================
# Main App
# ============================================================================

def main():
    """Main application entry point."""
    # Render sidebar and get settings
    settings = render_sidebar()

    # Header
    st.markdown("""
    <div class="app-header">
        <h1>📄 Document Q&A Assistant</h1>
        <p>Upload PDF documents and ask questions. Powered by a custom fine-tuned LLM with RAG.</p>
    </div>
    """, unsafe_allow_html=True)

    # Check if documents are loaded
    if not st.session_state.documents:
        display_no_documents()

        # Show sample questions
        st.markdown("### How to use")
        st.markdown("""
        1. **Upload** one or more PDF documents using the sidebar
        2. Click **Process Documents** to extract and index the content
        3. **Ask questions** about your documents in the chat below
        4. View **source citations** and retrieved context with each answer
        """)
        return

    # Display document info
    doc_names = [d.document_name for d in st.session_state.documents]
    st.caption(f"Active documents: {', '.join(doc_names)}")

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            # Show citations for assistant messages
            if message["role"] == "assistant" and "results" in message:
                if message["results"]:
                    st.markdown("---")
                    display_citations(message["results"])
                    display_context_expander(message["results"])

    # Chat input
    if question := st.chat_input("Ask a question about your documents..."):
        # Display user message
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                answer_text, results, gen_info = generate_response(question, settings)

            if answer_text is None:
                # No relevant context found
                display_no_answer()
                answer_text = (
                    "The answer could not be found in the uploaded documents. "
                    "The retrieved context did not contain sufficient information."
                )
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer_text,
                    "results": [],
                })
            else:
                st.markdown(answer_text)

                if gen_info:
                    st.caption(
                        f"Generated in {gen_info.generation_time:.2f}s | "
                        f"{gen_info.tokens_generated} tokens | "
                        f"Model: {gen_info.model_name.split('/')[-1]} | "
                        f"{'Fine-tuned' if gen_info.has_adapter else 'Base model'}"
                    )

                if results:
                    st.markdown("---")
                    display_citations(results)
                    display_context_expander(results)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer_text,
                    "results": results,
                })

            # Update conversation history
            st.session_state.conversation_history.append({
                "question": question,
                "answer": answer_text,
            })


if __name__ == "__main__":
    main()
