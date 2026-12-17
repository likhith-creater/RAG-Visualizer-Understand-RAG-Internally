# RAG Visualizer – Understand RAG Internally

> **Don't just ask AI. See how AI thinks, searches and answers.**

An interactive, educational **Retrieval-Augmented Generation (RAG)** dashboard built with **Streamlit**, **PyMuPDF**, **LangChain Text Splitters**, **Sentence Transformers**, **ChromaDB**, and **Plotly**. Instead of hiding RAG behind a black-box chatbot, it exposes every internal stage—from raw PDF byte extraction and overlapping chunk boundaries to 384-D vector embeddings, cosine similarity search, context-injected prompts, and cited LLM answers.

---

## Architecture Overview

```text
USER (Upload PDF / Ask Question)
  └── Streamlit Dual-Panel Dashboard (app.py)
        ├── INDEXING PHASE
        │     1. Document Upload       (uploads/ + file metadata)
        │     2. Document Loading      (rag/document_loader.py via PyMuPDF)
        │     3. Text Chunking         (rag/text_chunker.py via RecursiveCharacterTextSplitter)
        │     4. Embedding Generation  (rag/embedding_engine.py via SentenceTransformers)
        │     5. Vector Storage        (rag/vector_store.py via ChromaDB HNSW Cosine Index)
        └── QUERY PHASE
              6. Query Embedding       (rag/embedding_engine.py)
              7. Semantic Search       (rag/vector_store.py Top-K Cosine Similarity)
              8. Context Injection     (rag/retriever.py Prompt Builder)
              9. LLM Response          (rag/response_generator.py Gemini / OpenAI / Ollama / Offline)
```

---

## Key Features

- **Dual Execution Modes**:
  - **Automatic Mode**: Runs the entire indexing or query pipeline immediately and updates all visualizers.
  - **Learning Mode (Step-by-Step)**: Pauses after each stage with `[← Previous Step]` / `[Next Step →]` controls and `"What happened internally?"` explanations.
- **Chunk Explorer**: Inspect Chunk IDs, page attribution, character/word counts, length distribution charts, and highlighted **chunk overlap** boundaries.
- **Embedding Explorer**: View vector dimensions (e.g., 384-D), first-10 values, L2 norm, dimension activation bar plots, and a **2D PCA projection** plotting chunks alongside the user query vector.
- **ChromaDB Vector DB Explorer**: Browse stored records, collection metadata, vector previews, and original text.
- **Semantic Search & Prompt Inspector**: Ranked cosine similarity bar charts plus the exact `SYSTEM INSTRUCTION + CONTEXT + QUESTION + INSTRUCTION` prompt sent to the LLM.
- **Multi-Backend LLM Support**: Works out-of-the-box with **Offline Grounded Synthesizer (No API Key)**, or connect **Google Gemini**, **OpenAI**, or **Ollama (Local)**.
- **Pipeline Logs & Processing Metrics**: Real-time millisecond latency breakdown and chronological event log.

---

## Project Structure

```text
rag-visualizer/
├── app.py                        # Main dual-panel Streamlit application
├── components/
│   ├── sidebar.py                # Mode, chunking, embedding, retrieval, and LLM controls
│   ├── pipeline_visualizer.py    # Live 9-stage pipeline diagram & Learning Mode navigator
│   ├── chunk_viewer.py           # Extracted text viewer & Chunk Explorer
│   ├── embedding_viewer.py       # Embedding stats, PCA projection & ChromaDB Explorer
│   └── search_results.py         # Semantic search charts, Prompt Inspector & Logs/Metrics
├── rag/
│   ├── document_loader.py        # PyMuPDF page-by-page extraction & metadata
│   ├── text_chunker.py           # RecursiveCharacterTextSplitter + overlap detector
│   ├── embedding_engine.py       # SentenceTransformer encoder & PCA 2D projection
│   ├── vector_store.py           # Persistent ChromaDB cosine-similarity store
│   ├── retriever.py              # Query embedding, search & prompt construction
│   └── response_generator.py     # Gemini, OpenAI, Ollama & Offline synthesizer
├── utils/
│   ├── helpers.py                # Timer, PipelineLogger, formatting, collection naming
│   └── sample_pdf.py             # Generates Artificial_Intelligence_Notes.pdf sample
├── database/chroma_db/           # Persistent ChromaDB storage
├── uploads/                      # Uploaded PDFs
├── tests/                        # Automated pipeline verification tests
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup & Running Locally

1. **Install dependencies**:
   ```bash
   py -3.13 -m pip install -r requirements.txt
   ```
2. *(Optional)* Configure API keys in `.env` (or enter them directly in the Streamlit sidebar):
   ```env
   GOOGLE_API_KEY=your_key_here
   OPENAI_API_KEY=your_key_here
   ```
3. **Launch the dashboard**:
   ```bash
   py -3.13 -m streamlit run app.py
   ```
4. **Try it immediately**: Click **Load Sample AI Notes PDF** in the sidebar and ask `"What is Artificial Intelligence?"`.
