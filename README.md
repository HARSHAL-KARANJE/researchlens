# ResearchLens

A Retrieval-Augmented Generation (RAG) application for document-based
question answering using semantic retrieval and locally hosted
language models.

## Project Structure

```text
researchlens/
│
├── src/
│   ├── __init__.py
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── pdf_loader.py
│   │   ├── preprocessing.py
│   │   └── chunking.py
│   ├── embeddings/
│   │   ├── __init__.py
│   │   └── embedding_model.py
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── vector_store.py
│   │   └── retriever.py
│   ├── generation/
│   │   ├── __init__.py
│   │   ├── prompt_builder.py
│   │   └── llm.py
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── rag_pipeline.py
│   └── utils/
│       ├── __init__.py
│       └── logger.py
│
├── api/
│   ├── __init__.py
│   ├── main.py
│   ├── routes.py
│   └── schemas.py
│
├── config/
│   ├── __init__.py
│   └── settings.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── indexes/
│
├── notebooks/
├── evaluation/
├── tests/
├── docs/
│
├── main.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
└── README.md
```

## Directory and File Responsibilities

### 1. src/

Contains the core RAG engine and application logic, independent
of the API and user interface.

#### ingestion/

Responsible for converting raw documents into structured text chunks.

| File | Purpose |
|---|---|
| pdf_loader.py | Loads PDF documents and extracts text, page numbers and source metadata. |
| preprocessing.py | Cleans extracted text by removing unwanted characters, formatting and unnecessary whitespace. |
| chunking.py | Splits processed text into smaller passages with configurable chunk size and overlap while preserving metadata. |

#### embeddings/

Responsible for converting text into numerical vector representations.

| File | Purpose |
|---|---|
| embedding_model.py | Loads the pretrained embedding model and generates embeddings for document chunks and user queries. |

#### retrieval/

Responsible for vector storage, indexing and relevant document retrieval.

| File | Purpose |
|---|---|
| vector_store.py | Creates, saves, loads and searches FAISS indexes while maintaining vector-to-document mappings. |
| retriever.py | Coordinates query embedding and vector search to select the most relevant document chunks. |

#### generation/

Responsible for preparing prompts and generating answers.

| File | Purpose |
|---|---|
| prompt_builder.py | Combines the user question, retrieved context and system instructions into a structured prompt. |
| llm.py | Communicates with the locally hosted LLM through Ollama to generate responses. |

#### pipeline/

Responsible for coordinating the complete RAG workflow.

| File | Purpose |
|---|---|
| rag_pipeline.py | Connects ingestion, embedding generation, retrieval and answer generation into a unified workflow. |

#### utils/

Contains shared utilities used across different modules.

| File | Purpose |
|---|---|
| logger.py | Configures application logging for debugging, error tracking and execution monitoring. |

All `__init__.py` files define regular Python packages and support
organized module imports.

### 2. api/

Provides the REST API interface for interacting with the RAG engine.

| File | Purpose |
|---|---|
| main.py | Initializes the FastAPI application and registers routes. |
| routes.py | Defines API endpoints and connects incoming requests to the RAG pipeline. |
| schemas.py | Defines request and response data models using Pydantic for validation. |

### 3. config/

Centralizes application configuration.

| File | Purpose |
|---|---|
| settings.py | Loads environment variables and manages model names, storage paths, chunk sizes and retrieval parameters. |

### 4. data/

Stores locally generated and uploaded application data.

| Folder | Purpose |
|---|---|
| raw/ | Stores original uploaded documents. |
| processed/ | Stores extracted text, processed chunks and associated metadata. |
| indexes/ | Stores generated FAISS vector indexes. |

### 5. Supporting Directories

| Directory | Purpose |
|---|---|
| notebooks/ | Jupyter notebooks for experimentation, visualization and model exploration. |
| evaluation/ | Scripts and datasets for measuring retrieval accuracy, answer quality and latency. |
| tests/ | Automated unit and integration tests for application components. |
| docs/ | Technical documentation, architecture diagrams and design decisions. |

### 6. Root-Level Files

| File | Purpose |
|---|---|
| main.py | Entry point for executing the RAG pipeline directly from the terminal. |
| requirements.txt | Lists Python dependencies required by the project. |
| .env | Stores local environment variables and sensitive configuration. Excluded from Git. |
| .env.example | Provides a configuration template without sensitive values. |
| .gitignore | Prevents sensitive files, generated data, caches and virtual environments from being committed. |
| README.md | Documents the repository structure and module responsibilities. |
| .gitkeep | Placeholder used to track otherwise empty directories in Git. |

## Module Connections

### Document Ingestion Flow

```mermaid
flowchart TD
    A[pdf_loader.py] --> B[preprocessing.py]
    B --> C[chunking.py]
    C --> D[embedding_model.py]
    D --> E[vector_store.py]
    E --> F[(FAISS Index)]
    C --> G[(Text and Metadata)]
```

### Question Answering Flow

```mermaid
flowchart TD
    A[User Question] --> B[embedding_model.py]
    B --> C[retriever.py]
    C --> D[vector_store.py]
    D --> E[Relevant Document Chunks]
    E --> F[prompt_builder.py]
    A --> F
    F --> G[llm.py]
    G --> H[Generated Answer]
```

### Application Entry Points

```mermaid
flowchart TD
    A[Terminal] --> B[main.py]
    C[HTTP Request] --> D[api/main.py]
    D --> E[api/routes.py]
    B --> F[rag_pipeline.py]
    E --> F
    F --> G[Ingestion]
    F --> H[Embeddings]
    F --> I[Retrieval]
    F --> J[Generation]
```

The RAG pipeline coordinates the individual modules.
Both the command-line interface and REST API reuse the same
core application logic.