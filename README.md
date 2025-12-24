# Ollama RAG with FastAPI (Chat Memory & Multi-Document Support)

This repository demonstrates a step-by-step progression from basic LLM usage to a production-style Retrieval-Augmented Generation (RAG) system, built using Ollama (Qwen models), FastAPI, sentence embeddings, and chat memory.

The project is designed as a learning + portfolio repo, where each file builds on the previous concept.

## 🚀 Features

- Local LLM inference using Ollama (Qwen 2.5)
- Chat memory (conversation context handling)
- Retrieval-Augmented Generation (RAG)
- Semantic search using embeddings
- Single-document and multi-document RAG
- FastAPI-based REST APIs
- Modular, incremental learning structure

## 📁 Project Structure & File Descriptions

### Core Chat & RAG Progression

**1_multiple_bots.py**  
Basic chatbot demo using Ollama with different bot personalities (e.g., math tutor, data science mentor) defined via system prompts.

**2_chat_memory.py**  
Chatbot enhanced with in-memory conversation history, allowing the LLM to reference previous messages.

**3_rag_chat.py**  
First RAG implementation — answers questions strictly from a loaded insurance document.

**4_rag_retrieve.py**  
RAG system using keyword-based retrieval; document is chunked into 500-word blocks and matched via word overlap.

**5_rag_query_embeddings.py**  
Semantic RAG using SentenceTransformer embeddings and cosine similarity instead of keyword matching.

### FastAPI Servers

**6_api.py**  
FastAPI server exposing a /chat endpoint for single-document RAG using embeddings.

**7_chat_history.py**  
FastAPI server combining RAG + chat memory, enabling contextual follow-up questions.

**8_multi_doc_rag.py**  
Multi-document RAG API with source-aware retrieval from multiple PDFs.

### Utilities & Helpers

**bots.py**  
Defines reusable bot personalities and system prompts (math tutor, data science mentor, etc.).

**extract_from_pdf.py**  
Utility to extract text from a PDF and save it as a .txt file.

**build_embeddings_500_word.py**  
Chunks a document into 500-word blocks and generates embeddings using SentenceTransformer.

**rebuild_embeddings_8_line.py**  
Alternative embedding builder that chunks documents every 8 lines for section-based retrieval.

**multi_pdf_embedder.py**  
Batch embedding generator for multiple PDFs; tracks source document per chunk.

## 🧠 Architecture Overview

- Document ingestion (PDF → text → chunks)
- Embedding generation using SentenceTransformer
- Semantic retrieval via cosine similarity
- Context injection into LLM prompt
- Optional chat memory appended to messages
- LLM response via Ollama API

## ⚙️ Tech Stack

- Python
- Ollama (Qwen 2.5 models)
- FastAPI
- SentenceTransformers
- scikit-learn
- NumPy
- Uvicorn

## ▶️ Running the API

```bash
uvicorn 6_api:app --reload
```

Or for chat memory / multi-doc RAG:

```bash
uvicorn 7_chat_history:app --reload
uvicorn 8_multi_doc_rag:app --reload
```

Test using:

- Swagger UI → http://127.0.0.1:8000/docs
- curl
- Postman

## 📌 Notes on Chat Memory

- Chat memory is stored in-memory (Python variable).
- It persists only while the server is running.
- Restarting the server clears the memory.
- This is intentional for learning; production systems would use Redis / DB.

## 🎯 Learning Goals of This Repo

- Understand how RAG actually works, step by step
- Learn prompt construction with retrieved context
- See why embeddings outperform keyword search
- Understand stateful vs stateless chat
- Build confidence in LLM system design

## 📄 License

This project is for educational and portfolio purposes.

### If you want, next we can:

- ✨ Polish this README for recruiters
- 🧱 Add architecture diagram (ASCII or image)
- 🔒 Add .gitignore
- 🚀 Prepare this as a portfolio project explanation for interviews