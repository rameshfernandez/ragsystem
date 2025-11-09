# ragsystem
RAG Chatbot (Retrieval-Augmented Generation)

A lightweight, RAG chatbot built with LangChain, FAISS, and Ollama.  
It ingests PDF documents, chunks them intelligently using semantic heuristics, embeds with Sentence Transformers, and retrieves context using a hybrid dense + sparse retrieval mechanism.

Features

- Hybrid Retrieval: FAISS (dense) + BM25 (keyword-based)
- Semantic chunking using cosine similarity between sentences
- Content guardrails for safe and focused queries
- Persistent FAISS vector store
- Modular architecture with clear separation (Ingestion, Guardrail, Retrieval, Response)
- Works with Granite 3.3 (default) via Ollama

SETUP
1. Clone the repository
```bash
git clone https://github.com/rameshfernandez/ragsystem.git
cd ragsystem

2. Install dependencies
3. Add sample documents
4. Start Ollama
5. Run the chatbot

