"""
Generate sample AI/ML PDF documents for demonstration.

Creates two PDFs covering different topics to demonstrate
multi-document retrieval and cross-document questions.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import fitz  # PyMuPDF


def create_sample_pdf_1(output_path: str):
    """Create a sample PDF about AI and Machine Learning fundamentals."""
    doc = fitz.open()

    pages_content = [
        # Page 1
        (
            "Introduction to Artificial Intelligence and Machine Learning",
            """Artificial Intelligence (AI) is a broad field of computer science concerned with building smart machines capable of performing tasks that typically require human intelligence. AI encompasses many sub-fields, including machine learning, natural language processing, computer vision, and robotics.

Machine learning (ML) is a subset of AI that provides systems the ability to automatically learn and improve from experience without being explicitly programmed. Machine learning focuses on the development of computer programs that can access data and use it to learn for themselves.

The key distinction between traditional programming and machine learning is that in traditional programming, a programmer writes rules that transform input data into desired output. In machine learning, the algorithm learns rules from input data and expected output."""
        ),
        # Page 2
        (
            "Types of Machine Learning",
            """There are three main types of machine learning:

1. Supervised Learning: The algorithm learns from labeled training data. Each training example consists of an input and a desired output. The goal is to learn a mapping from inputs to outputs. Common algorithms include linear regression, decision trees, and neural networks.

2. Unsupervised Learning: The algorithm learns patterns from unlabeled data without any predetermined correct answers. The system tries to find hidden structure in the data. Common approaches include clustering (K-means, hierarchical clustering) and dimensionality reduction (PCA, t-SNE).

3. Reinforcement Learning: The algorithm learns by interacting with an environment. It receives rewards or penalties for actions and learns to maximize cumulative reward over time. This approach is used in game playing, robotics, and autonomous vehicles."""
        ),
        # Page 3
        (
            "Deep Learning and Neural Networks",
            """Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers (hence "deep") to progressively extract higher-level features from raw input.

A neural network consists of layers of interconnected nodes (neurons). The most basic architecture includes:
- Input layer: receives the raw data
- Hidden layers: perform computations and feature extraction
- Output layer: produces the final result

Key deep learning architectures include:
- Convolutional Neural Networks (CNNs): primarily used for image processing
- Recurrent Neural Networks (RNNs): designed for sequential data like text and time series
- Transformers: use self-attention mechanisms for parallel processing of sequences

Deep learning has achieved remarkable success in tasks like image recognition, speech recognition, natural language understanding, and game playing."""
        ),
        # Page 4
        (
            "Natural Language Processing",
            """Natural Language Processing (NLP) is a branch of artificial intelligence that helps computers understand, interpret, and manipulate human language. NLP combines computational linguistics with statistical, machine learning, and deep learning models.

Key NLP tasks include:
- Text classification: categorizing text into predefined groups
- Named Entity Recognition (NER): identifying entities like names, locations, dates
- Sentiment analysis: determining the emotional tone of text
- Machine translation: translating text between languages
- Question answering: automatically answering questions based on text
- Text summarization: creating concise summaries of longer documents

Modern NLP heavily relies on transformer-based models like BERT, GPT, and T5, which use pre-training on large text corpora followed by fine-tuning on specific tasks."""
        ),
        # Page 5
        (
            "Large Language Models and Fine-Tuning",
            """Large Language Models (LLMs) are deep learning models trained on massive amounts of text data. They can generate human-like text, answer questions, write code, and perform various language tasks.

Pre-training involves training the model on a large corpus of text to learn language patterns, grammar, facts, and reasoning abilities. Fine-tuning then adapts the pre-trained model to specific tasks or domains using a smaller, task-specific dataset.

Parameter-Efficient Fine-Tuning (PEFT) techniques like LoRA (Low-Rank Adaptation) allow fine-tuning with minimal additional parameters. LoRA works by:
1. Freezing the pre-trained model weights
2. Adding small trainable rank decomposition matrices
3. Training only these additional matrices (typically 0.1-1% of parameters)
4. Merging the trained matrices for inference

This approach makes fine-tuning feasible on consumer hardware while maintaining model quality."""
        ),
    ]

    for title, content in pages_content:
        page = doc.new_page()
        # Title
        page.insert_text((72, 60), title, fontsize=16, fontname="helv")
        # Content - write line by line to handle wrapping
        y_pos = 100
        for paragraph in content.split("\n"):
            paragraph = paragraph.strip()
            if not paragraph:
                y_pos += 15
                continue

            # Simple word wrap at ~80 chars per line
            words = paragraph.split()
            line = ""
            for word in words:
                if len(line + " " + word) > 85:
                    page.insert_text((72, y_pos), line.strip(), fontsize=10.5)
                    y_pos += 15
                    line = word
                else:
                    line = line + " " + word if line else word

            if line:
                page.insert_text((72, y_pos), line.strip(), fontsize=10.5)
                y_pos += 15

    doc.save(output_path)
    doc.close()
    print(f"Created: {output_path} ({len(pages_content)} pages)")


def create_sample_pdf_2(output_path: str):
    """Create a sample PDF about RAG and Vector Databases."""
    doc = fitz.open()

    pages_content = [
        # Page 1
        (
            "Retrieval-Augmented Generation (RAG)",
            """Retrieval-Augmented Generation (RAG) is a technique that enhances large language model outputs by incorporating information retrieved from external knowledge sources. Instead of relying solely on the model's trained parameters, RAG retrieves relevant documents and uses them as additional context for generating responses.

The RAG pipeline consists of several key steps:
1. Document ingestion: loading and preprocessing source documents
2. Chunking: splitting documents into smaller, meaningful segments
3. Embedding: converting text chunks into vector representations
4. Indexing: storing vectors in a searchable database
5. Retrieval: finding the most relevant chunks for a query
6. Generation: using retrieved context to generate grounded answers

RAG offers several advantages over pure LLM approaches:
- Reduces hallucination by grounding responses in actual documents
- Allows updating knowledge without retraining the model
- Provides source citations for verifiable answers
- Works with private or domain-specific documents"""
        ),
        # Page 2
        (
            "Vector Databases and Similarity Search",
            """Vector databases are specialized database systems designed to efficiently store, index, and search high-dimensional vector embeddings. Unlike traditional databases that use exact matching, vector databases use approximate nearest neighbor (ANN) algorithms.

Popular vector database solutions include:
- FAISS (Facebook AI Similarity Search): open-source library by Meta for efficient similarity search
- ChromaDB: open-source embedding database for AI applications
- Pinecone: managed vector database service
- Weaviate: open-source vector search engine

FAISS supports multiple index types:
- IndexFlatL2: exact search using L2 distance (brute force)
- IndexFlatIP: exact search using inner product (cosine similarity with normalized vectors)
- IndexIVFFlat: approximate search using inverted file index
- IndexHNSW: approximate search using Hierarchical Navigable Small World graphs

For small to medium datasets (under 1 million vectors), exact search with IndexFlatIP provides the best accuracy without significant speed concerns."""
        ),
        # Page 3
        (
            "Text Embeddings",
            """Text embeddings are dense vector representations of text in a continuous vector space. They capture semantic meaning, allowing similar texts to have similar vector representations.

Embedding models convert text into fixed-dimensional vectors. Popular embedding models include:
- all-MiniLM-L6-v2: 384 dimensions, fast, good general-purpose quality
- text-embedding-ada-002: OpenAI's embedding model, 1536 dimensions
- e5-large: strong multilingual embeddings

Key properties of good embeddings:
- Semantic similarity: similar texts should have similar embeddings
- Clustering: related concepts should cluster together in vector space
- Transfer learning: embeddings trained on general data transfer well to specific domains

Cosine similarity is the most common metric for comparing embeddings. It measures the cosine of the angle between two vectors, ranging from -1 (opposite) to 1 (identical). For normalized vectors, cosine similarity equals the dot product."""
        ),
        # Page 4
        (
            "Document Chunking Strategies",
            """Chunking is the process of splitting documents into smaller segments for embedding and retrieval. The choice of chunking strategy significantly impacts retrieval quality.

Key considerations for chunking:
- Chunk size: Too small and chunks lose context; too large and they become less specific. Typical range: 200-1000 characters.
- Overlap: Adding overlap between chunks prevents information loss at boundaries. Typical overlap: 10-20% of chunk size.
- Boundaries: Preferably split at natural boundaries (sentences, paragraphs) rather than mid-word.

Common chunking approaches:
1. Fixed-size: split text into chunks of fixed character or token count
2. Sentence-based: split at sentence boundaries
3. Paragraph-based: split at paragraph breaks
4. Semantic: split based on topic changes (more complex)

The optimal chunk size depends on the embedding model's context window, the nature of the documents, and the types of questions expected. For technical documents, larger chunks (500-800 tokens) tend to preserve more context, while for FAQ-style content, smaller chunks (200-400 tokens) may provide more precise retrieval."""
        ),
        # Page 5
        (
            "Hallucination Control in RAG Systems",
            """Hallucination occurs when a language model generates information that sounds plausible but is factually incorrect or not supported by the provided context. In RAG systems, multiple strategies can be employed to reduce hallucination:

1. Retrieval Threshold: Set a minimum similarity score for retrieved chunks. If no chunk meets the threshold, the system should refuse to answer rather than generating potentially incorrect information.

2. Prompt Grounding: Explicitly instruct the model to answer only based on the provided context and to acknowledge when information is not available.

3. Source Citations: Require the model to cite specific sources for each claim, making it easier to verify accuracy.

4. Context Window Management: Ensure the most relevant context is prioritized and that the context window is not overloaded with irrelevant information.

5. Post-processing: Implement checks that verify generated claims against the retrieved context.

6. Temperature Control: Lower temperature values produce more deterministic outputs, reducing the likelihood of creative fabrication.

A well-designed RAG system should prioritize accuracy over completeness, explicitly stating when information is unavailable rather than making unsupported claims."""
        ),
    ]

    for title, content in pages_content:
        page = doc.new_page()
        page.insert_text((72, 60), title, fontsize=16, fontname="helv")
        y_pos = 100
        for paragraph in content.split("\n"):
            paragraph = paragraph.strip()
            if not paragraph:
                y_pos += 15
                continue
            words = paragraph.split()
            line = ""
            for word in words:
                if len(line + " " + word) > 85:
                    page.insert_text((72, y_pos), line.strip(), fontsize=10.5)
                    y_pos += 15
                    line = word
                else:
                    line = line + " " + word if line else word
            if line:
                page.insert_text((72, y_pos), line.strip(), fontsize=10.5)
                y_pos += 15

    doc.save(output_path)
    doc.close()
    print(f"Created: {output_path} ({len(pages_content)} pages)")


def main():
    """Generate sample PDFs in the data/uploads directory."""
    output_dir = Path(__file__).parent / "data" / "uploads"
    output_dir.mkdir(parents=True, exist_ok=True)

    create_sample_pdf_1(str(output_dir / "AI_ML_Fundamentals.pdf"))
    create_sample_pdf_2(str(output_dir / "RAG_and_Vector_Databases.pdf"))

    print(f"\nSample PDFs created in: {output_dir}")


if __name__ == "__main__":
    main()
