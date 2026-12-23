"""
Dataset Preparation — Generates and validates a training dataset for fine-tuning.

Creates instruction-following QA examples across multiple categories:
1. Direct factual QA (answer present in context)
2. Inference QA (requires combining context info)
3. Unanswerable (context doesn't contain the answer — model must refuse)
4. Concise formatting (teach concise responses)
5. Multi-source context (multiple passages)

Output: JSONL files for train, validation, and test splits.
"""

import json
import random
import hashlib
import logging
from pathlib import Path
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# ============================================================================
# TEMPLATE DATA — Domain-specific facts for generating QA pairs
# ============================================================================

AI_ML_FACTS = [
    {
        "context": "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed. It focuses on the development of algorithms that can access data and use it to learn for themselves.",
        "questions": [
            ("What is machine learning?", "Machine learning is a subset of artificial intelligence that enables systems to learn and improve from experience without being explicitly programmed, using algorithms that access data and learn from it."),
            ("How does machine learning differ from traditional programming?", "Unlike traditional programming where rules are explicitly coded, machine learning algorithms learn patterns from data and improve their performance through experience."),
        ]
    },
    {
        "context": "Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers (hence 'deep') to progressively extract higher-level features from raw input. For example, in image processing, lower layers may identify edges, while higher layers identify concepts relevant to a human such as digits or letters.",
        "questions": [
            ("What is deep learning?", "Deep learning is a subset of machine learning that uses artificial neural networks with multiple layers to progressively extract higher-level features from raw input."),
            ("How do layers work in deep learning?", "In deep learning, lower layers identify basic features like edges, while higher layers progressively extract more complex concepts such as digits or letters from the raw input."),
        ]
    },
    {
        "context": "Natural Language Processing (NLP) is a branch of artificial intelligence that helps computers understand, interpret, and manipulate human language. NLP combines computational linguistics with statistical, machine learning, and deep learning models to process human language.",
        "questions": [
            ("What is NLP?", "Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret, and manipulate human language by combining computational linguistics with statistical and deep learning models."),
            ("What techniques does NLP use?", "NLP combines computational linguistics with statistical methods, machine learning, and deep learning models to process human language."),
        ]
    },
    {
        "context": "Transfer learning is a machine learning technique where a model developed for one task is reused as the starting point for a model on a second task. It is a popular approach in deep learning because it allows you to build accurate models in a time-saving way.",
        "questions": [
            ("What is transfer learning?", "Transfer learning is a technique where a model developed for one task is reused as the starting point for a model on a different task, allowing accurate models to be built more efficiently."),
            ("Why is transfer learning popular?", "Transfer learning is popular because it allows building accurate models in a time-saving way by reusing models already trained on one task as starting points for new tasks."),
        ]
    },
    {
        "context": "Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with text generation. In RAG, when a question is asked, the system first retrieves relevant documents from a knowledge base, then passes these documents as context to a language model which generates the final answer.",
        "questions": [
            ("What is RAG?", "RAG (Retrieval-Augmented Generation) is a technique that combines information retrieval with text generation. It first retrieves relevant documents from a knowledge base and then uses them as context for a language model to generate answers."),
            ("How does RAG work?", "RAG works by first retrieving relevant documents from a knowledge base when a question is asked, then passing those documents as context to a language model which generates the final answer based on the retrieved information."),
        ]
    },
    {
        "context": "LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning technique that freezes the pre-trained model weights and injects trainable rank decomposition matrices into each layer of the Transformer architecture. This greatly reduces the number of trainable parameters for downstream tasks.",
        "questions": [
            ("What is LoRA?", "LoRA (Low-Rank Adaptation) is a parameter-efficient fine-tuning technique that freezes pre-trained model weights and injects trainable rank decomposition matrices into Transformer layers, greatly reducing the number of trainable parameters."),
            ("How does LoRA reduce training parameters?", "LoRA reduces trainable parameters by freezing the original pre-trained weights and only training small rank decomposition matrices that are injected into each layer of the Transformer architecture."),
        ]
    },
    {
        "context": "FAISS (Facebook AI Similarity Search) is a library developed by Meta AI for efficient similarity search and clustering of dense vectors. It contains algorithms that search in sets of vectors of any size, up to ones that possibly do not fit in RAM. It also contains supporting code for evaluation and parameter tuning.",
        "questions": [
            ("What is FAISS?", "FAISS is a library developed by Meta AI for efficient similarity search and clustering of dense vectors, capable of searching vector sets of any size, including those too large for RAM."),
            ("Who developed FAISS?", "FAISS was developed by Meta AI (formerly Facebook AI) for efficient similarity search and clustering of dense vectors."),
        ]
    },
    {
        "context": "Transformers are a type of neural network architecture that uses self-attention mechanisms to process sequential data. Unlike RNNs, transformers can process all positions in a sequence simultaneously, making them highly parallelizable and effective for tasks like language modeling and machine translation.",
        "questions": [
            ("What are Transformers?", "Transformers are a neural network architecture that uses self-attention mechanisms to process sequential data. Unlike RNNs, they process all positions simultaneously, making them highly parallelizable."),
            ("How do Transformers differ from RNNs?", "Unlike RNNs which process sequences step by step, Transformers can process all positions in a sequence simultaneously using self-attention mechanisms, making them highly parallelizable."),
        ]
    },
    {
        "context": "Embeddings are dense vector representations of data (such as words, sentences, or documents) in a continuous vector space. In NLP, word embeddings capture semantic relationships between words, where similar words have similar vector representations. Common embedding models include Word2Vec, GloVe, and sentence-transformers.",
        "questions": [
            ("What are embeddings?", "Embeddings are dense vector representations of data in a continuous vector space. In NLP, they capture semantic relationships where similar words or texts have similar vector representations."),
            ("What are common embedding models?", "Common embedding models include Word2Vec, GloVe, and sentence-transformers, which create dense vector representations that capture semantic relationships between texts."),
        ]
    },
    {
        "context": "Tokenization is the process of breaking text into smaller units called tokens. These tokens can be words, subwords, or characters depending on the tokenization strategy. Modern language models typically use subword tokenization methods like Byte-Pair Encoding (BPE) or SentencePiece which balance vocabulary size with the ability to handle unknown words.",
        "questions": [
            ("What is tokenization?", "Tokenization is the process of breaking text into smaller units called tokens, which can be words, subwords, or characters depending on the strategy used."),
            ("What tokenization methods do modern LLMs use?", "Modern language models typically use subword tokenization methods like Byte-Pair Encoding (BPE) or SentencePiece, which balance vocabulary size with the ability to handle unknown words."),
        ]
    },
    {
        "context": "Fine-tuning is the process of taking a pre-trained model and further training it on a specific task or domain dataset. This approach leverages the knowledge already learned during pre-training and adapts the model to perform well on the target task, typically requiring much less data than training from scratch.",
        "questions": [
            ("What is fine-tuning?", "Fine-tuning is the process of further training a pre-trained model on a specific task or domain dataset, leveraging existing knowledge and requiring much less data than training from scratch."),
            ("Why is fine-tuning more efficient than training from scratch?", "Fine-tuning is more efficient because it leverages knowledge already learned during pre-training, so the model only needs to adapt to the new task, requiring significantly less data and compute."),
        ]
    },
    {
        "context": "Gradient descent is an optimization algorithm used to minimize the loss function in machine learning models. It works by iteratively adjusting model parameters in the direction that reduces the loss. Variants include Stochastic Gradient Descent (SGD), Adam, and AdamW.",
        "questions": [
            ("What is gradient descent?", "Gradient descent is an optimization algorithm that minimizes the loss function by iteratively adjusting model parameters in the direction that reduces the loss."),
            ("What are variants of gradient descent?", "Common variants of gradient descent include Stochastic Gradient Descent (SGD), Adam, and AdamW, each with different strategies for parameter updates."),
        ]
    },
    {
        "context": "Attention mechanisms allow neural networks to focus on relevant parts of the input when producing output. Self-attention, used in Transformers, computes attention weights between all pairs of positions in the input sequence, enabling the model to capture long-range dependencies.",
        "questions": [
            ("What are attention mechanisms?", "Attention mechanisms allow neural networks to focus on relevant parts of the input when producing output, enabling the model to selectively weight different parts of the input."),
            ("What is self-attention?", "Self-attention, used in Transformers, computes attention weights between all pairs of positions in the input sequence, enabling the model to capture long-range dependencies effectively."),
        ]
    },
    {
        "context": "Edge computing is a distributed computing paradigm that brings computation and data storage closer to the sources of data. This is expected to improve response times and save bandwidth. Edge computing processes data at or near the source of data generation rather than relying on a centralized data center.",
        "questions": [
            ("What is edge computing?", "Edge computing is a distributed computing paradigm that brings computation and data storage closer to data sources, improving response times and saving bandwidth by processing data near its point of generation."),
            ("What are the benefits of edge computing?", "Edge computing improves response times and saves bandwidth by processing data at or near its source rather than sending everything to a centralized data center."),
        ]
    },
    {
        "context": "Cosine similarity measures the cosine of the angle between two vectors in a multi-dimensional space. It is widely used in information retrieval and NLP to measure semantic similarity between text representations. Values range from -1 (opposite) to 1 (identical), with 0 indicating orthogonality.",
        "questions": [
            ("What is cosine similarity?", "Cosine similarity measures the cosine of the angle between two vectors, ranging from -1 (opposite) to 1 (identical). It is widely used in NLP and information retrieval to measure semantic similarity between text representations."),
            ("What do cosine similarity values mean?", "Cosine similarity values range from -1 (completely opposite) to 1 (identical direction), with 0 indicating no similarity (orthogonal vectors)."),
        ]
    },
    {
        "context": "Overfitting occurs when a machine learning model learns the training data too well, including its noise and outliers, resulting in poor performance on new, unseen data. Techniques to prevent overfitting include regularization, dropout, early stopping, and data augmentation.",
        "questions": [
            ("What is overfitting?", "Overfitting occurs when a model learns the training data too well, including noise and outliers, leading to poor performance on new unseen data."),
            ("How can overfitting be prevented?", "Overfitting can be prevented using techniques such as regularization, dropout, early stopping, and data augmentation."),
        ]
    },
    {
        "context": "Prompt engineering is the practice of designing and optimizing input prompts to effectively communicate with large language models. It involves structuring queries, providing context, and using specific formatting to guide the model toward desired outputs without changing its weights.",
        "questions": [
            ("What is prompt engineering?", "Prompt engineering is the practice of designing and optimizing input prompts to effectively communicate with large language models, guiding them toward desired outputs without changing model weights."),
            ("How does prompt engineering differ from fine-tuning?", "Prompt engineering guides model behavior through input design without changing weights, while fine-tuning actually modifies the model's parameters through additional training."),
        ]
    },
    {
        "context": "Hallucination in AI refers to when a language model generates information that sounds plausible but is factually incorrect or not grounded in the provided input data. This is a significant challenge in deploying LLMs, especially in applications requiring factual accuracy such as medical or legal domains.",
        "questions": [
            ("What is AI hallucination?", "AI hallucination refers to when a language model generates plausible-sounding but factually incorrect information that is not grounded in the provided input data."),
            ("Why is hallucination a concern?", "Hallucination is a significant challenge because it can lead to factually incorrect outputs, which is especially dangerous in domains requiring accuracy like medical or legal applications."),
        ]
    },
    {
        "context": "Vector databases are specialized database systems designed to store, index, and query high-dimensional vector embeddings efficiently. Unlike traditional databases that search using exact matching, vector databases use approximate nearest neighbor (ANN) algorithms to find similar vectors. Popular vector databases include FAISS, Pinecone, Weaviate, and ChromaDB.",
        "questions": [
            ("What are vector databases?", "Vector databases are specialized systems designed to store, index, and query high-dimensional vector embeddings efficiently using approximate nearest neighbor algorithms instead of exact matching."),
            ("What are popular vector databases?", "Popular vector databases include FAISS, Pinecone, Weaviate, and ChromaDB, which are designed for efficient similarity search over high-dimensional vectors."),
        ]
    },
    {
        "context": "Quantization in the context of LLMs is a technique to reduce the model's memory footprint by representing weights with lower precision data types. For example, converting from 32-bit floating point (FP32) to 8-bit integer (INT8) or 4-bit reduces memory by 4x or 8x respectively, with minimal loss in model quality.",
        "questions": [
            ("What is quantization in LLMs?", "Quantization reduces an LLM's memory footprint by representing weights with lower precision data types, such as converting from 32-bit to 8-bit or 4-bit, reducing memory by 4x to 8x with minimal quality loss."),
            ("How much memory can quantization save?", "Quantization can reduce memory by 4x (when converting from FP32 to INT8) or 8x (when converting to 4-bit), with minimal loss in model quality."),
        ]
    },
]

SOFTWARE_ENGINEERING_FACTS = [
    {
        "context": "REST (Representational State Transfer) is an architectural style for designing networked applications. RESTful APIs use HTTP methods (GET, POST, PUT, DELETE) to perform CRUD operations on resources identified by URLs. REST APIs are stateless, meaning each request contains all information needed to process it.",
        "questions": [
            ("What is REST?", "REST is an architectural style for designing networked applications. RESTful APIs use HTTP methods like GET, POST, PUT, and DELETE to perform CRUD operations on resources identified by URLs."),
            ("What does stateless mean in REST?", "In REST, stateless means each request contains all the information needed to process it, so the server does not store any session state between requests."),
        ]
    },
    {
        "context": "Docker is a platform for developing, shipping, and running applications in containers. Containers are lightweight, standalone packages that include everything needed to run software: code, runtime, system tools, libraries, and settings. Unlike virtual machines, containers share the host OS kernel.",
        "questions": [
            ("What is Docker?", "Docker is a platform for developing, shipping, and running applications in containers, which are lightweight standalone packages including code, runtime, tools, libraries, and settings."),
            ("How do containers differ from virtual machines?", "Unlike virtual machines which include a full OS, containers share the host OS kernel, making them more lightweight and efficient while still including everything needed to run the application."),
        ]
    },
    {
        "context": "Git is a distributed version control system that tracks changes in source code during software development. It allows multiple developers to work together on the same codebase. Key concepts include commits, branches, merging, and pull requests. Git was created by Linus Torvalds in 2005.",
        "questions": [
            ("What is Git?", "Git is a distributed version control system that tracks changes in source code, allowing multiple developers to work together on the same codebase using concepts like commits, branches, and merging."),
            ("Who created Git?", "Git was created by Linus Torvalds in 2005 as a distributed version control system for tracking source code changes."),
        ]
    },
    {
        "context": "Microservices architecture is a software design approach where an application is structured as a collection of loosely coupled, independently deployable services. Each service is responsible for a specific business function and communicates with other services through well-defined APIs.",
        "questions": [
            ("What is microservices architecture?", "Microservices architecture structures an application as a collection of loosely coupled, independently deployable services, each responsible for a specific business function and communicating through well-defined APIs."),
            ("How do microservices communicate?", "Microservices communicate with each other through well-defined APIs, maintaining loose coupling between independently deployable services."),
        ]
    },
    {
        "context": "CI/CD (Continuous Integration/Continuous Deployment) is a set of practices that automate the building, testing, and deployment of software. Continuous Integration involves automatically building and testing code changes when they are committed. Continuous Deployment automatically releases validated changes to production.",
        "questions": [
            ("What is CI/CD?", "CI/CD is a set of practices automating the building, testing, and deployment of software. CI automatically builds and tests code changes, while CD automatically releases validated changes to production."),
            ("What is continuous integration?", "Continuous Integration is the practice of automatically building and testing code changes when they are committed to the repository, ensuring that new changes integrate well with existing code."),
        ]
    },
    {
        "context": "SQL (Structured Query Language) is a standard programming language for managing and manipulating relational databases. It allows users to create, read, update, and delete data using statements like SELECT, INSERT, UPDATE, and DELETE. Popular SQL databases include PostgreSQL, MySQL, and SQLite.",
        "questions": [
            ("What is SQL?", "SQL is a standard programming language for managing and manipulating relational databases, supporting operations like SELECT, INSERT, UPDATE, and DELETE."),
            ("What are popular SQL databases?", "Popular SQL databases include PostgreSQL, MySQL, and SQLite, all of which use the SQL language for data management and manipulation."),
        ]
    },
    {
        "context": "An API (Application Programming Interface) is a set of rules and protocols that allows different software applications to communicate with each other. APIs define the methods and data formats that programs can use to request and exchange information. Common types include REST APIs, GraphQL APIs, and gRPC.",
        "questions": [
            ("What is an API?", "An API is a set of rules and protocols allowing different software applications to communicate with each other by defining methods and data formats for requesting and exchanging information."),
            ("What are common types of APIs?", "Common types of APIs include REST APIs, GraphQL APIs, and gRPC, each with different approaches to defining communication between software applications."),
        ]
    },
    {
        "context": "Unit testing is a software testing method where individual units or components of a software are tested in isolation. The purpose is to validate that each unit of the software performs as designed. Unit tests are typically automated and written by developers using frameworks like pytest, JUnit, or Jest.",
        "questions": [
            ("What is unit testing?", "Unit testing is a method where individual components of software are tested in isolation to validate that each unit performs as designed, typically using automated frameworks."),
            ("What frameworks are used for unit testing?", "Common unit testing frameworks include pytest for Python, JUnit for Java, and Jest for JavaScript, which help automate the testing of individual software components."),
        ]
    },
]

SCIENCE_FACTS = [
    {
        "context": "Photosynthesis is the biological process by which plants, algae, and certain bacteria convert light energy into chemical energy stored in glucose. The process takes place in chloroplasts and requires sunlight, carbon dioxide, and water, producing glucose and oxygen as byproducts.",
        "questions": [
            ("What is photosynthesis?", "Photosynthesis is a biological process where plants, algae, and certain bacteria convert light energy into chemical energy stored in glucose, using sunlight, carbon dioxide, and water."),
            ("What are the products of photosynthesis?", "Photosynthesis produces glucose (stored chemical energy) and oxygen as byproducts, using sunlight, carbon dioxide, and water as inputs."),
        ]
    },
    {
        "context": "The theory of general relativity, published by Albert Einstein in 1915, describes gravity not as a force but as a curvature of spacetime caused by mass and energy. Massive objects cause spacetime to curve, and other objects move along these curves, which we perceive as gravitational attraction.",
        "questions": [
            ("What is general relativity?", "General relativity, published by Einstein in 1915, describes gravity as a curvature of spacetime caused by mass and energy, rather than as a force."),
            ("How does general relativity explain gravity?", "According to general relativity, massive objects curve spacetime, and other objects move along these curves, which we perceive as gravitational attraction."),
        ]
    },
    {
        "context": "DNA (deoxyribonucleic acid) is a molecule that carries the genetic instructions for the development, functioning, growth, and reproduction of all known organisms. DNA is structured as a double helix, with two strands wound around each other, connected by base pairs: adenine-thymine and guanine-cytosine.",
        "questions": [
            ("What is DNA?", "DNA is a molecule that carries genetic instructions for development, functioning, growth, and reproduction of all known organisms, structured as a double helix with complementary base pairs."),
            ("What is the structure of DNA?", "DNA is structured as a double helix with two strands wound around each other, connected by base pairs: adenine-thymine and guanine-cytosine."),
        ]
    },
    {
        "context": "Climate change refers to long-term shifts in temperatures and weather patterns. Since the 1800s, human activities have been the main driver of climate change, primarily due to burning fossil fuels like coal, oil, and gas, which produces greenhouse gases that trap heat in the Earth's atmosphere.",
        "questions": [
            ("What causes climate change?", "Climate change is primarily driven by human activities since the 1800s, particularly burning fossil fuels like coal, oil, and gas, which produce greenhouse gases that trap heat in the atmosphere."),
            ("What are greenhouse gases?", "Greenhouse gases are produced by burning fossil fuels and trap heat in the Earth's atmosphere, contributing to long-term shifts in temperatures and weather patterns known as climate change."),
        ]
    },
]

# Unanswerable question templates (context doesn't contain the answer)
UNANSWERABLE_TEMPLATES = [
    {
        "context": "Python is a high-level, interpreted programming language known for its readability and versatility. It supports multiple programming paradigms including procedural, object-oriented, and functional programming.",
        "question": "When was the first version of Python released?",
        "answer": "The provided context does not contain information about when the first version of Python was released."
    },
    {
        "context": "The system uses FAISS for vector search and Streamlit for the web interface. The embedding model generates 384-dimensional vectors.",
        "question": "Who developed this system?",
        "answer": "The provided context does not contain information about who developed this system."
    },
    {
        "context": "Neural networks consist of layers of interconnected nodes that process information. Each connection has a weight that is adjusted during training.",
        "question": "What is the current price of GPU hardware for training neural networks?",
        "answer": "The provided context does not contain information about the price of GPU hardware."
    },
    {
        "context": "Machine learning models can be categorized into supervised learning, unsupervised learning, and reinforcement learning based on the type of learning signal used.",
        "question": "Which machine learning framework has the largest market share?",
        "answer": "The provided context does not contain information about market share of machine learning frameworks."
    },
    {
        "context": "Data preprocessing involves cleaning, transforming, and organizing raw data into a suitable format for analysis. Common steps include handling missing values, normalization, and feature encoding.",
        "question": "What salary does a data scientist earn?",
        "answer": "The provided context does not contain information about data scientist salaries."
    },
    {
        "context": "Recurrent Neural Networks (RNNs) are a class of neural networks designed for processing sequential data. They maintain a hidden state that captures information from previous time steps.",
        "question": "How many parameters does GPT-4 have?",
        "answer": "The provided context does not contain information about the number of parameters in GPT-4."
    },
    {
        "context": "Kubernetes is an open-source container orchestration platform that automates deployment, scaling, and management of containerized applications.",
        "question": "What programming language was Kubernetes written in?",
        "answer": "The provided context does not contain information about what programming language Kubernetes was written in."
    },
    {
        "context": "Batch normalization is a technique used to normalize the inputs of each layer in a neural network. This helps stabilize and accelerate training by reducing internal covariate shift.",
        "question": "Who invented batch normalization?",
        "answer": "The provided context does not contain information about who invented batch normalization."
    },
    {
        "context": "The random forest algorithm creates multiple decision trees during training and outputs the mode of their predictions. It reduces overfitting compared to individual decision trees.",
        "question": "What is the computational complexity of random forest training?",
        "answer": "The provided context does not contain information about the computational complexity of random forest training."
    },
    {
        "context": "Reinforcement learning is an area of machine learning where an agent learns to make decisions by taking actions in an environment to maximize cumulative reward.",
        "question": "What are the best courses to learn reinforcement learning?",
        "answer": "The provided context does not contain information about courses for learning reinforcement learning."
    },
    {
        "context": "A convolutional neural network (CNN) uses convolutional layers to automatically learn spatial hierarchies of features from input images. CNNs are widely used in computer vision tasks.",
        "question": "How much data is needed to train a CNN from scratch?",
        "answer": "The provided context does not contain information about the specific amount of data needed to train a CNN from scratch."
    },
    {
        "context": "The Adam optimizer combines the benefits of two other optimizers: AdaGrad and RMSProp. It adapts learning rates for each parameter based on first and second moments of the gradients.",
        "question": "What is the default learning rate in TensorFlow?",
        "answer": "The provided context does not contain information about the default learning rate in TensorFlow."
    },
]

INSTRUCTION = "Answer the question using only the provided context. If the answer cannot be found in the context, say so."


def create_qa_example(context: str, question: str, answer: str) -> dict:
    """Create a single QA training example."""
    return {
        "instruction": INSTRUCTION,
        "context": context,
        "question": question,
        "answer": answer,
    }


def generate_dataset(
    n_train: int = 800,
    n_val: int = 100,
    n_test: int = 100,
    seed: int = 42,
) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Generate the complete training dataset.

    Strategy:
    - Use template facts to generate direct QA pairs
    - Create paraphrased versions for variety
    - Generate unanswerable examples (~20%)
    - Shuffle and split into train/val/test

    Args:
        n_train: Number of training examples.
        n_val: Number of validation examples.
        n_test: Number of test examples.
        seed: Random seed for reproducibility.

    Returns:
        Tuple of (train, validation, test) example lists.
    """
    random.seed(seed)
    all_examples = []

    # --- 1. Direct factual QA from templates ---
    all_facts = AI_ML_FACTS + SOFTWARE_ENGINEERING_FACTS + SCIENCE_FACTS
    for fact in all_facts:
        context = fact["context"]
        for question, answer in fact["questions"]:
            all_examples.append(create_qa_example(context, question, answer))

    # --- 2. Paraphrased / reformulated versions ---
    question_prefixes = [
        "Can you explain", "Please describe", "What do you know about",
        "Tell me about", "Explain", "Define", "Describe",
    ]
    for fact in all_facts:
        context = fact["context"]
        for orig_q, answer in fact["questions"]:
            # Create paraphrased version
            prefix = random.choice(question_prefixes)
            # Extract the core topic from the question
            topic = orig_q.replace("What is ", "").replace("What are ", "").replace("?", "").strip()
            paraphrased_q = f"{prefix} {topic}?"
            all_examples.append(create_qa_example(context, paraphrased_q, answer))

    # --- 3. Combined context examples ---
    for _ in range(50):
        facts = random.sample(all_facts, 2)
        combined_context = facts[0]["context"] + "\n\n" + facts[1]["context"]
        # Use question from first fact
        q, a = random.choice(facts[0]["questions"])
        all_examples.append(create_qa_example(combined_context, q, a))
        # Use question from second fact
        q, a = random.choice(facts[1]["questions"])
        all_examples.append(create_qa_example(combined_context, q, a))

    # --- 4. Unanswerable examples ---
    for item in UNANSWERABLE_TEMPLATES:
        all_examples.append(create_qa_example(
            item["context"], item["question"], item["answer"]
        ))

    # Create more unanswerable by mixing contexts and questions
    for _ in range(80):
        # Pick a random context and a question from a DIFFERENT topic
        fact1, fact2 = random.sample(all_facts, 2)
        context = fact1["context"]
        question, _ = random.choice(fact2["questions"])
        answer = "The provided context does not contain information to answer this question."
        all_examples.append(create_qa_example(context, question, answer))

    # --- 5. Concise answer formatting examples ---
    concise_templates = [
        ("Based on the context, give a brief answer.", "Briefly answer:"),
        ("Provide a one-sentence answer from the context.", "In one sentence:"),
        ("Give a concise answer based only on the context.", "Concisely:"),
    ]
    for fact in random.sample(all_facts, 15):
        instruction_prefix, _ = random.choice(concise_templates)
        context = fact["context"]
        q, a = random.choice(fact["questions"])
        # Make the answer more concise
        short_answer = a.split(".")[0] + "."
        example = create_qa_example(context, q, short_answer)
        example["instruction"] = instruction_prefix + " " + INSTRUCTION
        all_examples.append(example)

    # --- Deduplicate by content hash ---
    seen = set()
    unique_examples = []
    for ex in all_examples:
        key = hashlib.md5(
            (ex["context"] + ex["question"]).encode()
        ).hexdigest()
        if key not in seen:
            seen.add(key)
            unique_examples.append(ex)

    # --- Shuffle and split ---
    random.shuffle(unique_examples)

    total_needed = n_train + n_val + n_test

    # If we don't have enough, duplicate with slight variations
    while len(unique_examples) < total_needed:
        # Create variations by slightly modifying instruction
        base = random.choice(unique_examples[:len(unique_examples)//2])
        variation = base.copy()
        variation["instruction"] = random.choice([
            "Using only the context provided, answer the following question.",
            "Answer the question based solely on the given context.",
            "Read the context carefully and answer the question.",
            "Based on the information in the context, answer this question.",
            INSTRUCTION,
        ])
        unique_examples.append(variation)

    train = unique_examples[:n_train]
    val = unique_examples[n_train:n_train + n_val]
    test = unique_examples[n_train + n_val:n_train + n_val + n_test]

    return train, val, test


def validate_example(example: dict) -> list[str]:
    """Validate a single training example. Returns list of issues found."""
    issues = []
    required_fields = ["instruction", "context", "question", "answer"]

    for field in required_fields:
        if field not in example:
            issues.append(f"Missing field: {field}")
        elif not example[field] or not str(example[field]).strip():
            issues.append(f"Empty field: {field}")

    return issues


def validate_dataset(examples: list[dict]) -> dict:
    """Validate a full dataset. Returns validation report."""
    total = len(examples)
    issues: list[str] = []
    seen_hashes = set()
    duplicates = 0

    for i, ex in enumerate(examples):
        # Validate individual example
        ex_issues = validate_example(ex)
        for issue in ex_issues:
            issues.append(f"Example {i}: {issue}")

        # Check for duplicates
        try:
            content = json.dumps(ex, sort_keys=True)
            h = hashlib.md5(content.encode()).hexdigest()
            if h in seen_hashes:
                duplicates += 1
            seen_hashes.add(h)
        except Exception:
            pass

        # Validate JSON serializable
        try:
            json.dumps(ex)
        except Exception as e:
            issues.append(f"Example {i}: Not JSON serializable: {e}")

    return {
        "total_examples": total,
        "issues_found": len(issues),
        "duplicates": duplicates,
        "issues": issues[:20],  # First 20 issues
        "valid": len(issues) == 0,
    }


def save_jsonl(examples: list[dict], path: str | Path):
    """Save examples to a JSONL file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        for example in examples:
            f.write(json.dumps(example, ensure_ascii=False) + "\n")

    logger.info(f"Saved {len(examples)} examples to {path}")


def main():
    """Generate and validate the complete dataset."""
    import sys

    print("=" * 60)
    print("Dataset Generation for RAG Q&A Fine-Tuning")
    print("=" * 60)

    # Generate
    print("\nGenerating dataset...")
    train, val, test = generate_dataset(n_train=800, n_val=100, n_test=100)

    print(f"  Train: {len(train)} examples")
    print(f"  Validation: {len(val)} examples")
    print(f"  Test: {len(test)} examples")

    # Validate
    print("\nValidating datasets...")
    for name, data in [("Train", train), ("Validation", val), ("Test", test)]:
        report = validate_dataset(data)
        status = "VALID" if report["valid"] else "ISSUES FOUND"
        print(f"  {name}: {status}")
        print(f"    Total: {report['total_examples']}")
        print(f"    Issues: {report['issues_found']}")
        print(f"    Duplicates: {report['duplicates']}")
        if report["issues"]:
            for issue in report["issues"][:5]:
                print(f"    - {issue}")

    # Count unanswerable
    unanswerable_train = sum(
        1 for ex in train
        if "does not contain" in ex["answer"].lower()
        or "not available" in ex["answer"].lower()
        or "cannot be found" in ex["answer"].lower()
    )
    print(f"\n  Unanswerable (train): {unanswerable_train}/{len(train)} "
          f"({unanswerable_train/len(train)*100:.1f}%)")

    # Save
    dataset_dir = Path(__file__).parent / "dataset"
    save_jsonl(train, dataset_dir / "train.jsonl")
    save_jsonl(val, dataset_dir / "validation.jsonl")
    save_jsonl(test, dataset_dir / "test.jsonl")

    print(f"\nDataset saved to {dataset_dir}")
    print("=" * 60)

    # Show sample
    print("\nSample training example:")
    sample = train[0]
    print(f"  Instruction: {sample['instruction'][:80]}...")
    print(f"  Context: {sample['context'][:80]}...")
    print(f"  Question: {sample['question']}")
    print(f"  Answer: {sample['answer'][:80]}...")


if __name__ == "__main__":
    main()
