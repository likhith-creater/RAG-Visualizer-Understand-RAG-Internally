# 🔍 RAG Visualizer – Understand RAG Internally

### Don't just ask AI. See how AI searches, retrieves and generates answers.

RAG Visualizer is an interactive AI application that demonstrates the internal working of **Retrieval-Augmented Generation (RAG)**.

Users can upload PDF documents, ask questions related to their content, and visualize every stage of the RAG pipeline, from document loading to final answer generation.

Unlike a normal PDF chatbot, this project allows users to understand what happens behind the scenes when an AI application processes documents and answers questions.

---

## 👨‍💻 About This Project

As part of my AI Engineer learning journey, I studied RAG architecture, document processing, embeddings, semantic search and vector databases.

Instead of just learning these concepts theoretically, I decided to implement them in a single application.

This project is my practical implementation of the concepts I learned during Days 22–24 of my AI learning journey.

---

## 📚 What I Learned & Implemented

| Learning Concept | Practical Implementation |
|---|---|
| RAG Architecture | Implemented a complete RAG pipeline |
| Document Loading | Extracted text from uploaded PDF documents |
| Text Chunking | Divided documents into smaller text chunks |
| Chunk Size & Overlap | Implemented configurable chunking |
| Embeddings | Converted text chunks into numerical vectors |
| Vector Representation | Displayed generated embedding vectors |
| Semantic Search | Retrieved relevant information based on meaning |
| Vector Databases | Integrated ChromaDB for vector storage |
| Similarity Search | Identified relevant document chunks |
| Prompt Construction | Combined user questions with retrieved context |
| LLM Integration | Generated answers using retrieved information |
| Source Citations | Displayed document references and page numbers |

---

## 🚀 Application Workflow

The application demonstrates the following pipeline:

```text
           PDF UPLOAD
                |
                v
        DOCUMENT LOADING
                |
                v
         TEXT EXTRACTION
                |
                v
            CHUNKING
                |
                v
       EMBEDDING GENERATION
                |
                v
         VECTOR STORAGE
            (ChromaDB)
                |
                v
          USER QUESTION
                |
                v
         QUERY EMBEDDING
                |
                v
          SEMANTIC SEARCH
                |
                v
       RETRIEVE RELEVANT CHUNKS
                |
                v
        CONTEXT CONSTRUCTION
                |
                v
          LLM GENERATION
                |
                v
           FINAL ANSWER
```

---

## ✨ Key Features

- 📄 **PDF Upload:** Upload documents and process their contents.
- 📖 **Document Loading:** Extract text from PDF documents.
- ✂️ **Chunk Explorer:** View individual chunks generated from documents.
- 🔢 **Embedding Explorer:** Visualize numerical embedding representations.
- 🗄️ **Vector Database Explorer:** Inspect stored vectors and metadata.
- 🔎 **Semantic Search:** Retrieve relevant information using vector similarity.
- 💬 **PDF Question Answering:** Ask questions about uploaded documents.
- 🧠 **RAG Pipeline Visualization:** Understand every stage of RAG processing.
- 📌 **Source Citations:** Identify the source document and relevant page.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive user interface |
| LangChain | Document processing and text splitting |
| PyMuPDF | PDF text extraction |
| Sentence Transformers | Embedding generation |
| ChromaDB | Vector database |
| Plotly | Data visualization |
| LLM API | Answer generation |

---

## 📂 Project Structure

```text
rag-visualizer/
│
├── app.py
│
├── components/
│   ├── sidebar.py
│   ├── pipeline_visualizer.py
│   ├── chunk_viewer.py
│   ├── embedding_viewer.py
│   └── search_results.py
│
├── rag/
│   ├── document_loader.py
│   ├── text_chunker.py
│   ├── embedding_engine.py
│   ├── vector_store.py
│   ├── retriever.py
│   └── response_generator.py
│
├── database/
│   └── chroma_db/
│
├── uploads/
│
├── utils/
│   └── helpers.py
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## 🎯 Project Objective

The main objective is to understand and demonstrate how a RAG-based AI application works internally.

This project focuses on making normally hidden AI processing steps visible and understandable.

It can also serve as an interactive learning tool for students and beginners exploring Large Language Models, embeddings, vector databases and RAG architecture.

---

## 👨‍🎓 My Learning Journey

I'm currently pursuing **5th Semester Information Science and Engineering (ISE)** at Don Bosco Institute of Technology, Bengaluru.

I'm exploring Artificial Intelligence, Large Language Models, LangChain, RAG architectures and AI application development.

My learning approach:

**Learn a concept → Understand its working → Implement it → Build a project → Share my progress.**

This project is another step in my journey towards becoming an AI Engineer.

---

## 🔮 Future Improvements

- Support multiple PDF uploads.
- Add multiple document retrieval.
- Implement RAG evaluation.
- Add hallucination detection techniques.
- Improve source citation accuracy.
- Compare different embedding models.
- Add retrieval performance metrics.
- Implement advanced retrieval strategies.

---

## 🤝 Connect

**Likhith R**  
5th Semester – Information Science and Engineering  
Don Bosco Institute of Technology, Bengaluru.

Building, learning and exploring AI one project at a time. 🚀

---

⭐ If you find this project useful, consider giving it a star!
