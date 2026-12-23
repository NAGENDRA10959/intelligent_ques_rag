# Intelligent Document Q&A Assistant using RAG and a Custom Fine-Tuned LLM

An end-to-end, production-structured AI application built for document-grounded question answering. The project combines **Retrieval-Augmented Generation (RAG)** using **FAISS** vector search with a **custom LoRA fine-tuned open-source LLM (SmolLM2-360M-Instruct)** trained specifically for context adherence, concise answers, and refusal behavior.

---

## 1. Problem Statement & Project Objective

Standard commercial LLM APIs can be expensive, rely on third-party cloud data transmission, and may hallucinate when answering questions about specific private documents. Furthermore, base open-source LLMs often struggle to strictly adhere to retrieved context or properly refuse to answer when information is absent.

### Objective:
Build a complete, modular, and privacy-preserving Document Q&A system that:
1. Ingests, cleans, and chunks multi-page PDF documents page-by-page.
2. Generates semantic embeddings locally using `sentence-transformers`.
3. Stores vector embeddings and chunk metadata in a **FAISS** vector database.
4. Uses a **custom fine-tuned LLM (SmolLM2-360M-Instruct + LoRA)** to generate grounded answers using retrieved context.
5. Provides exact source citations (document name, page number, chunk ID, similarity score).
6. Refuses to answer when context is insufficient (hallucination prevention).
7. Maintains conversation history for follow-up questions.
8. Provides a clean, modern **Streamlit** user interface and comprehensive evaluation suite.

---

## 2. System Architecture

### Application (RAG) Architecture
```
User
  │
  ▼
Streamlit Web Interface (app.py)
  │
  ├──► PDF Processor (ingestion/pdf_loader.py + text_cleaner.py)
  │      │
  │      ▼
  │    Chunker (ingestion/chunker.py) [Configurable size/overlap]
  │      │
  │      ▼
  │    Embedding Model (embeddings/embedding_model.py) [all-MiniLM-L6-v2]
  │      │
  │      ▼
  │    FAISS Vector Store (vectorstore/faiss_store.py) + Metadata JSON
  │
  └──► User Question
         │
         ▼
       Retriever (retrieval/retriever.py) [Top-K & Similarity Thresholding]
         │
         ▼
       Retrieved Context + Conversation History
         │
         ▼
       Custom Fine-Tuned LLM (llm/model_loader.py + generator.py) [SmolLM2-360M-Instruct + LoRA]
         │
         ▼
       Grounded Answer + Page-Level Citations + Context Inspector
```

### Model Training Pipeline Architecture
```
Instruction/QA Template Generator (training/prepare_dataset.py)
  │
  ▼
Dataset Validation & Deduplication (800 Train / 100 Val / 100 Test JSONL)
  │
  ▼
Pretrained Base LLM (HuggingFaceTB/SmolLM2-360M-Instruct)
  │
  ▼
LoRA Adapter Configuration (r=16, alpha=32, target_modules=["q_proj", "v_proj"])
  │
  ▼
PyTorch / HuggingFace Trainer (training/train.py) [CPU-optimized]
  │
  ▼
Custom LoRA Model Adapter Saved (models/custom_rag_model/)
  │
  ▼
Evaluation & Benchmarking (training/evaluate.py & evaluation/evaluate_answers.py)
```

---

## 3. Training vs. RAG: Key Distinction

A common misconception in AI development is using fine-tuning to memorize specific documents. In this project:

| Concept | Purpose | Implementation |
|---|---|---|
| **Fine-Tuning (LoRA)** | Teaches the model **HOW** to respond (behavioral control, instruction following, strict context adherence, concise formatting, and refusal when context is missing). | Trained offline on `training/dataset/` using `peft` / `transformers`. Outputs a ~2MB LoRA adapter. |
| **RAG (FAISS Retrieval)** | Provides the model with **WHAT** to answer from (real-time document knowledge extracted from user PDFs at query time). | Ingests PDFs dynamically in `app.py`, chunks text, builds FAISS index, and feeds context into prompt. |

---

## 4. Technology Stack

- **Core & Logic:** Python 3.14, PyTorch (CPU)
- **Language Model & Fine-Tuning:** HuggingFace `transformers`, `peft` (LoRA adapter), `accelerate`
- **PDF Extraction:** PyMuPDF (`fitz`)
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`, 384 dimensions)
- **Vector Indexing:** `faiss-cpu` (IndexFlatIP for exact cosine similarity search)
- **Web UI:** Streamlit
- **Testing & Metrics:** `pytest`, `rouge-score`

---

## 5. Project Directory Structure

```
Project/
│
├── app.py                          # Main Streamlit Web Application
├── create_sample_pdfs.py           # Script to generate sample AI/ML PDFs
├── requirements.txt                # Dependency specifications
├── .env.example                    # Environment configuration template
├── .gitignore                      # Git exclusion rules
├── README.md                       # Comprehensive documentation
│
├── config/                         # Central settings module
│   ├── __init__.py
│   └── settings.py                 # Configurable parameters (Chunk size, Top-K, thresholds)
│
├── ingestion/                      # PDF processing pipeline
│   ├── __init__.py
│   ├── pdf_loader.py               # Page-by-page PDF text extraction
│   ├── text_cleaner.py             # Unicode, whitespace & hyphenation cleaning
│   └── chunker.py                  # Token/word-boundary aware chunking with overlap
│
├── embeddings/                     # Local vector embedding generation
│   ├── __init__.py
│   └── embedding_model.py          # SentenceTransformer wrapper (L2 normalized)
│
├── vectorstore/                    # Vector storage abstraction
│   ├── __init__.py
│   ├── base.py                     # Abstract Base VectorStore interface
│   ├── faiss_store.py              # FAISS IndexFlatIP store
│   └── metadata.py                 # JSON metadata store mapping vectors to page numbers
│
├── retrieval/                      # Search & filtering pipeline
│   ├── __init__.py
│   ├── retriever.py                # Question embedding, Top-K search & threshold filtering
│   └── reranker.py                 # Pass-through / extension interface for reranking
│
├── llm/                            # Language model inference engine
│   ├── __init__.py
│   ├── model_loader.py             # Base model + LoRA adapter loader & merger
│   ├── prompt.py                   # System prompts & chat template builder
│   └── generator.py                # Generation runner with latency metrics
│
├── training/                       # Custom LLM fine-tuning pipeline
│   ├── dataset/                    # Generated JSONL datasets
│   │   ├── train.jsonl (800 ex)
│   │   ├── validation.jsonl (100 ex)
│   │   └── test.jsonl (100 ex)
│   ├── prepare_dataset.py          # Controlled dataset generator & validator
│   ├── train.py                    # LoRA fine-tuning script
│   ├── evaluate.py                 # Test-set evaluation script (ROUGE-L, refusal rate)
│   ├── inference_test.py           # Interactive test CLI
│   └── README.md                   # Detailed training documentation
│
├── evaluation/                     # Automated evaluation tools
│   ├── __init__.py
│   ├── evaluate_retrieval.py       # Precision@K & Recall metrics
│   └── evaluate_answers.py         # End-to-end answer quality evaluation
│
├── ui/                             # Streamlit UI components
│   ├── __init__.py
│   └── components.py               # Citation cards, context expander, dashboard metrics
│
├── data/                           # Storage directory
│   ├── uploads/                    # PDF uploads
│   └── index/                      # FAISS index + metadata files
│
├── models/                         # Trained model artifacts
│   └── custom_rag_model/           # LoRA adapter checkpoint
│
└── tests/                          # Automated unit & integration tests
    ├── conftest.py                 # Pytest fixtures
    ├── test_pdf_loader.py
    ├── test_chunker.py
    ├── test_embeddings.py
    ├── test_retrieval.py
    ├── test_llm.py
    └── test_citations.py
```

---

## 6. Installation & Quickstart

### Prerequisites
- Python 3.10 to 3.14
- 8GB+ System RAM (16GB recommended)

### 1. Clone repository & install dependencies
```bash
# Navigate to project directory
cd Project

# Install dependencies
pip install -r requirements.txt
```

### 2. Generate sample demonstration PDFs
```bash
python create_sample_pdfs.py
```
*Creates `AI_ML_Fundamentals.pdf` and `RAG_and_Vector_Databases.pdf` in `data/uploads/`.*

### 3. Generate fine-tuning dataset
```bash
python training/prepare_dataset.py
```

### 4. Fine-tune custom LLM adapter (Optional if using base model fallback)
```bash
python training/train.py
```

### 5. Launch Streamlit Web UI
```bash
streamlit run app.py
```

---

## 7. Automated Testing & Verification

Run the test suite across all modular components:

```bash
# Run unit tests
python -m pytest tests/test_pdf_loader.py tests/test_chunker.py tests/test_citations.py tests/test_llm.py -v

# Run embedding & retrieval integration tests
python -m pytest tests/test_embeddings.py tests/test_retrieval.py -v

# Run retrieval evaluation
python evaluation/evaluate_retrieval.py

# Run model evaluation on test set
python training/evaluate.py
```

---

## 8. Sample Demonstration Scenario

1. **Upload PDFs:** In the Streamlit sidebar, upload `AI_ML_Fundamentals.pdf` and `RAG_and_Vector_Databases.pdf`.
2. **Process Documents:** Click "Process Documents". The dashboard will display total documents (2), total pages (10), chunks (~25), and vector embeddings.
3. **Ask Document Question:** 
   - *User:* `"What is RAG and how does it work?"`
   - *Assistant:* `"RAG (Retrieval-Augmented Generation) is a technique that enhances large language model outputs by incorporating information retrieved from external knowledge sources. It first retrieves relevant documents from a knowledge base and then uses them as context for generating answers."`
   - *Citations:* Displays Source 1 (`RAG_and_Vector_Databases.pdf` - Page 1) with similarity score.
4. **Follow-Up Question (Conversation History):**
   - *User:* `"What are its advantages?"`
   - *Assistant:* `"The main advantages of RAG include reducing hallucination by grounding responses in actual documents, allowing knowledge updates without retraining, providing source citations, and working with private or domain-specific documents."`
5. **Unanswerable Question (Refusal Verification):**
   - *User:* `"What is the stock price of Apple?"`
   - *Assistant:* `"The answer could not be found in the uploaded documents. The retrieved context did not contain sufficient information to answer this question reliably."`

---

## 9. Limitations & Future Improvements

- **CPU Latency:** Running full model generation on CPU takes ~2–5 seconds per question. GPU acceleration (CUDA) will provide instant responses.
- **Multimodal PDFs:** Scanned image-only PDFs currently require OCR pre-processing.
- **Future Improvements:**
  - Support for `chromadb` as an alternative vector store backend.
  - Adding a cross-encoder reranking model (`bge-reranker-base`).
  - Expanding training dataset to 5,000+ domain-specific instructions.

---

## 10. Interview Explanation Guide

**Q: Why fine-tune a small 360M model instead of using ChatGPT API?**
> *Answer:* Fine-tuning our own open-source model allows complete data privacy, offline execution, zero per-query API cost, and precise control over response format and refusal behavior. We fine-tuned the model on context adherence, while using RAG to dynamically inject document facts at runtime.

**Q: How does the system handle hallucination?**
> *Answer:* Hallucination is controlled at three levels:
> 1. **Retrieval Thresholding:** Filtering out search results below a configurable cosine similarity score (e.g. 0.3).
> 2. **Prompt Grounding & Fine-Tuned Refusal:** The model was trained specifically to say *"The answer could not be found in the uploaded documents"* when context lacks necessary facts.
> 3. **Mandatory Citations:** Every answer links directly back to the document name and page number.
