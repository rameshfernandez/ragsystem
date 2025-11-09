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
```
1. Clone the repository
bash
git clone https://github.com/rameshfernandez/ragsystem.git
cd ragsystem

2. Install dependencies
3. Add sample documents
4. Start Ollama
5. Run the chatbot

Folder Structure :

rag-chatbot/
├── app.py                # Main application
├── sample_docs/          # PDF files to index
├── faiss_db/             # Persistent FAISS index
├── rag_system.log        # System logs
├── requirements.txt
└── README.md

```
Few sample responses Screenshots:

<img width="1917" height="1010" alt="image" src="https://github.com/user-attachments/assets/3e7ab332-60eb-41d6-a8fb-b8bd1a095ce0" />
<img width="1919" height="1009" alt="image" src="https://github.com/user-attachments/assets/9d0eae72-8b7f-4a19-9af1-b20c2e468a90" />
follow-up question
<img width="1776" height="533" alt="image" src="https://github.com/user-attachments/assets/5205dfb1-31fd-4066-b6eb-2eb251d0e08b" />


