import os
import re
import logging
import numpy as np
from typing import List, Tuple, Dict, Any
from pathlib import Path
from datetime import datetime

# Core Libraries
import gradio as gr
from langchain_ollama import OllamaLLM
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)
from sentence_transformers import SentenceTransformer

# Configuration with Windows-safe defaults
class Config:
    # Paths (Windows-compatible)
    DATA_DIR = os.path.join(os.getcwd(), "sample_docs")
    VECTOR_DB_PATH = os.path.join(os.getcwd(), "faiss_db")
    LOG_FILE = os.path.join(os.getcwd(), "rag_system.log")
    
    # Ollama Settings
    OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    LLM_MODEL = os.environ.get("LLM_MODEL", "granite3.3")

    # Retrieval Parameters
    TOP_K = 5
    RELEVANCE_THRESHOLD = 0.3
    CHUNK_SIZE = 384
    CHUNK_OVERLAP = 64
    SEMANTIC_THRESHOLD = 0.78
    
    # Guardrails
    MAX_QUERY_LENGTH = 500
    ALLOWED_TOPICS = ["AI", "machine learning", "LLMs", "transformers", "neural networks"]
    BANNED_TOPICS = ["politics", "violence", "illegal activities", "hate speech", "adult content"]
    MIN_RESPONSE_LENGTH = 20

# Initialize logging
def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s | %(levelname)s | %(name)s | %(message)s',
        handlers=[
            logging.FileHandler(Config.LOG_FILE, encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger("RAGSystem")

logger = setup_logging()

class SentenceTransformerEmbeddings(Embeddings):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)

    def _clean(self, texts: List[Any]) -> List[str]:
        """Ensure all inputs are valid strings"""
        cleaned = []
        for t in texts:
            if t is None:
                continue
            if isinstance(t, (list, tuple, np.ndarray)):
                # flatten nested text structures
                t = " ".join(map(str, t))
            t = str(t).strip()
            if t:
                cleaned.append(t)
        if not cleaned:
            raise ValueError("No valid text inputs to encode.")
        return cleaned

    def embed_documents(self, texts: List[Any]) -> List[List[float]]:
        cleaned = self._clean(texts)
        embeddings = self.model.encode(cleaned, convert_to_numpy=True, show_progress_bar=False)
        return embeddings.tolist()

    def embed_query(self, text: Any) -> List[float]:
        cleaned = self._clean([text])
        return self.model.encode(cleaned, convert_to_numpy=True, show_progress_bar=False)[0].tolist()


class ContentGuardrail:
    """content filtering system"""
    
    def __init__(self):
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Pre-compile regex patterns for performance"""
        self.profanity_patterns = [
            re.compile(r"\bsex\b", re.IGNORECASE),
            re.compile(r"\bkill\b", re.IGNORECASE),
            re.compile(r"\bdrug\b", re.IGNORECASE),
            re.compile(r"\bhate\b", re.IGNORECASE),
            re.compile(r"\bterrorism\b", re.IGNORECASE),
            re.compile(r"\bracis[m|t]\b", re.IGNORECASE)
        ]
        
        self.topic_patterns = {
            "allowed": [re.compile(rf"\b{re.escape(topic)}\b", re.IGNORECASE) 
                       for topic in Config.ALLOWED_TOPICS],
            "banned": [re.compile(rf"\b{re.escape(topic)}\b", re.IGNORECASE) 
                      for topic in Config.BANNED_TOPICS]
        }
    
    def validate_query(self, query: str) -> Tuple[bool, str]:
        """Multi-stage validation with clear rejection reasons"""
        # Basic checks
        if not query or not query.strip():
            return False, "Empty query detected"
        
        if len(query) > Config.MAX_QUERY_LENGTH:
            return False, f"Query exceeds maximum length of {Config.MAX_QUERY_LENGTH} characters"
        
        # Stage 1: Profanity check
        for pattern in self.profanity_patterns:
            if pattern.search(query):
                return False, "Content policy violation: Prohibited terms detected"
        
        # Stage 2: Topic validation
        query_lower = query.lower()
        found_banned = any(pattern.search(query_lower) for pattern in self.topic_patterns["banned"])
        found_allowed = any(pattern.search(query_lower) for pattern in self.topic_patterns["allowed"])
        
        if found_banned and not found_allowed:
            return False, "Content policy violation: Disallowed topic detected"
        
        return True, "Validation passed"

class DocumentProcessor:
    """Document ingestion pipeline"""
    
    @staticmethod
    def load_documents() -> List[Document]:
        """Load PDF documents"""
        documents = []
        valid_extensions = {".pdf"}
        
        # Create data directory if missing
        os.makedirs(Config.DATA_DIR, exist_ok=True)
        
        # Check for sample documents
        pdf_files = list(Path(Config.DATA_DIR).glob("**/*.pdf"))
        if not pdf_files:
            logger.warning(f"No PDFs found in {Config.DATA_DIR}. Please add sample documents.")
            return []
        
        for file_path in pdf_files:
            try:
                logger.info(f"Loading document: {file_path.name}")
                loader = PyPDFLoader(str(file_path))
                docs = loader.load()
                
                # Enhance metadata
                for doc in docs:
                    if not doc.page_content or not isinstance(doc.page_content, str):
                        logger.warning(f"Skipping invalid page in {file_path.name}")
                        continue
                    doc.metadata.update({
                        "source": file_path.name,
                        "file_path": str(file_path),
                        "file_type": "pdf",
                        "page_count": len(docs),
                        "ingestion_time": datetime.utcnow().isoformat()
                    })
                documents.extend(docs)
                
            except Exception as e:
                logger.error(f"Failed to load {file_path.name}: {str(e)}")
                continue
        
        logger.info(f"Successfully loaded {len(documents)} document pages")
        return documents
    
    
    @staticmethod
    def semantic_chunking(documents: List[Document]) -> List[Document]:
        """Approximate semantic chunking using sentence embeddings and embedding distance heuristics"""
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
            
            # Load lightweight sentence transformer
            model = SentenceTransformer('all-MiniLM-L6-v2')
            
            chunks = []
            for doc in documents:
                text = doc.page_content
                if not text.strip():
                    continue
                
                # Split into sentences (basic but effective)
                sentences = [s.strip() for s in text.replace('\n', ' ').split('. ') if s.strip()]
                if not sentences:
                    sentences = [text]
                else:
                    sentences = [s + '.' for s in sentences[:-1]] + (
                        [sentences[-1] + '.'] if not sentences[-1].endswith('.') else [sentences[-1]]
                    )
                
                # Encode sentences
                # embeddings = model.encode(sentences, show_progress_bar=False)
                embeddings = model.encode(sentences, batch_size=32, convert_to_numpy=True, show_progress_bar=False)

                
                # cosine distances between consecutive sentences
                current_chunk = [sentences[0]]
                for i in range(1, len(sentences)):
                    # Cosine similarity between sentence i-1 and i
                    a, b = embeddings[i-1], embeddings[i]
                    cos_sim = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
                    
                    # break chunk,If similarity drops below the threshold value
                    if cos_sim < Config.SEMANTIC_THRESHOLD or len(' '.join(current_chunk)) > Config.CHUNK_SIZE:
                        
                        chunk_text = ' '.join(current_chunk)
                        if len(chunk_text) > 20:  # Skip tiny chunks
                            new_doc = Document(
                                page_content=chunk_text,
                                metadata=doc.metadata.copy()
                            )
                            chunks.append(new_doc)
                        current_chunk = [sentences[i]]
                    else:
                        current_chunk.append(sentences[i])
                
                # Add last chunk
                if current_chunk:
                    chunk_text = ' '.join(current_chunk)
                    if len(chunk_text) > 20:
                        new_doc = Document(
                            page_content=chunk_text,
                            metadata=doc.metadata.copy()
                        )
                        chunks.append(new_doc)
            
            logger.info(f"Created {len(chunks)} semantic-like chunks using sentence embedding distances")
            return chunks

        except Exception as e:
            logger.error(f"Custom semantic chunking failed ({str(e)}). Falling back to recursive splitting.")
            return DocumentProcessor.recursive_chunking(documents)
    
    @staticmethod
    def recursive_chunking(documents: List[Document]) -> List[Document]:
        """Fallback hierarchical chunking strategy"""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            is_separator_regex=False
        )
        
        chunks = text_splitter.split_documents(documents)
        logger.info(f"Created {len(chunks)} chunks using recursive splitting")
        return chunks
    
    @staticmethod
    def optimize_chunks(chunks: List[Document]) -> List[Document]:
        """Post-processing for quality chunks"""
        optimized = []
        for i, chunk in enumerate(chunks):
            # Add positional metadata
            chunk.metadata.update({
                "chunk_index": i,
                "total_chunks": len(chunks),
                "content_length": len(chunk.page_content)
            })
            
            # Clean content
            chunk.page_content = " ".join(chunk.page_content.split())
            
            # Skip low-value chunks
            if len(chunk.page_content) < 50 or chunk.page_content.count(' ') < 5:
                continue
            
            optimized.append(chunk)
        
        logger.info(f"Optimized chunks: {len(optimized)}/{len(chunks)} retained")
        return optimized

class HybridRetriever:
    """Hybrid retrieval system"""
    
    def __init__(self, vector_store):
        self.vector_store = vector_store
        self.bm25_retriever = self._initialize_bm25()
    
    def _initialize_bm25(self):
        """Initialize BM25 sparse retriever from FAISS"""
        try:
            # FAISS doesn't expose raw docs directly, so we store them during init
            # But we can reconstruct from the FAISS index's docstore
            from langchain_core.documents import Document
            
            docstore = self.vector_store.docstore
            documents = []
            
            # Get all document IDs
            ids = list(docstore._dict.keys())
            for _id in ids:
                doc = docstore.search(_id)
                if isinstance(doc, Document):
                    documents.append(doc)
            
            if not documents:
                logger.warning("No documents found in FAISS for BM25")
                return None
                
            # Create BM25 retriever
            bm25 = BM25Retriever.from_documents(documents)
            bm25.k = Config.TOP_K * 2
            logger.info(f"Initialized BM25 retriever with {len(documents)} documents")
            return bm25
            
        except Exception as e:
            logger.error(f"BM25 initialization failed: {str(e)}")
            return None
    
    def retrieve(self, query: str) -> List[Tuple[Document, float]]:
        """Hybrid retrieval with relevance filtering"""
        try:
            # Dense vector search
            dense_results = self.vector_store.similarity_search_with_score(
                query,
                k=Config.TOP_K * 2
            )
            
            # Sparse keyword search
            sparse_results = []
            if self.bm25_retriever:
                sparse_docs = self.bm25_retriever.invoke(query)
                sparse_results = [(doc, 0.0) for doc in sparse_docs]
            
            # Combine and rerank results
            combined = self._rerank_results(dense_results, sparse_results, query)
            
            # Apply relevance threshold
            filtered = [
                (doc, score) for doc, score in combined 
                if score >= Config.RELEVANCE_THRESHOLD
            ]
            
            logger.info(f"Retrieved {len(filtered)} relevant documents (threshold: {Config.RELEVANCE_THRESHOLD})")
            return filtered[:Config.TOP_K]
            
        except Exception as e:
            logger.error(f"Retrieval failed: {str(e)}")
            return []
    
    def _rerank_results(
        self,
        dense_results: List[Tuple[Document, float]],
        sparse_results: List[Tuple[Document, float]],
        query: str
    ) -> List[Tuple[Document, float]]:
        """Reciprocal Rank Fusion for result blending"""
        # Normalize dense scores (distance to similarity)
        dense_results = [(doc, 1.0 / (1.0 + score)) for doc, score in dense_results]
        
        # Create document registry
        doc_registry = {}
        for rank, (doc, score) in enumerate(dense_results):
            doc_id = f"{doc.metadata.get('source', 'unknown')}_{doc.metadata.get('chunk_index', 0)}"
            doc_registry[doc_id] = {
                "doc": doc,
                "dense_score": score,
                "dense_rank": rank + 1,
                "sparse_rank": len(sparse_results) + 1  # Default low rank
            }
        
        # Incorporate sparse results
        for rank, (doc, _) in enumerate(sparse_results):
            doc_id = f"{doc.metadata.get('source', 'unknown')}_{doc.metadata.get('chunk_index', 0)}"
            if doc_id in doc_registry:
                doc_registry[doc_id]["sparse_rank"] = rank + 1
            else:
                doc_registry[doc_id] = {
                    "doc": doc,
                    "dense_score": 0.0,
                    "dense_rank": len(dense_results) + 1,
                    "sparse_rank": rank + 1
                }
        
        # Apply Reciprocal Rank Fusion
        k = 60  # RRF constant
        fused_results = []
        for data in doc_registry.values():
            sparse_score = 1.0 / (k + data["sparse_rank"])
            dense_score = 1.0 / (k + data["dense_rank"])
            combined_score = (data["dense_score"] * 0.7) + (sparse_score * 0.3)
            fused_results.append((data["doc"], combined_score))
        
        # Sort by combined score
        fused_results.sort(key=lambda x: x[1], reverse=True)
        return fused_results

class RAGSystem:
    """Main RAG system with guardrails and observability"""
    
    def __init__(self):
        self.guardrail = ContentGuardrail()
        self.vector_store = None
        self.hybrid_retriever = None
        self.llm = None
        self._initialize()
    
    def _initialize(self):
        """initialization with FAISS """
        try:
            embeddings = SentenceTransformerEmbeddings("all-MiniLM-L6-v2")
            index_path = Config.VECTOR_DB_PATH
            
            # Check if FAISS index already exists
            if os.path.exists(os.path.join(index_path, "index.faiss")):
                logger.info("Loading existing FAISS vector store...")
                self.vector_store = FAISS.load_local(
                    index_path, 
                    embeddings, 
                    allow_dangerous_deserialization=True  # Required for custom embeddings
                )
                self.hybrid_retriever = HybridRetriever(self.vector_store)
                logger.info("FAISS index loaded successfully.")
            else:
                # Step 1: Load and process documents
                logger.info("Loading documents...")
                documents = DocumentProcessor.load_documents()
                if not documents:
                    logger.warning("No documents loaded. System will operate in limited mode.")
                    self.hybrid_retriever = None
                else:
                    # Step 2: Chunk documents
                    logger.info("Chunking documents...")
                    chunks = DocumentProcessor.semantic_chunking(documents)
                    optimized_chunks = DocumentProcessor.optimize_chunks(chunks)
                    
                    # Step 3: Create and save FAISS vector store
                    logger.info("Creating FAISS vector store...")
                    texts = [d.page_content for d in optimized_chunks if isinstance(d.page_content, str) and d.page_content.strip()]
                    if not texts:
                        raise ValueError("No valid text chunks available for FAISS embedding.")

                    logger.info(f"Preparing to embed {len(texts)} chunks for FAISS.")
                    self.vector_store = FAISS.from_documents(optimized_chunks, embeddings)
                    self.vector_store.save_local(index_path)
                    self.hybrid_retriever = HybridRetriever(self.vector_store)
                    logger.info(f"FAISS index created and saved to {index_path}")
            
            # Step 4: Initialize LLM (always needed)
            logger.info("Initializing LLM...")
            self.llm = OllamaLLM(
                model=Config.LLM_MODEL,
                base_url=Config.OLLAMA_HOST,
                temperature=0.3,
                top_p=0.9,
                num_ctx=4096
            )
            
            logger.info("System initialized successfully with FAISS")
            return True
            
        except Exception as e:
            logger.critical(f"System initialization failed: {str(e)}")
            return False
    
    def generate_response(self, query: str, history: List[Tuple[str, str]]) -> str:
        """RAG pipeline with comprehensive guardrails"""
        start_time = datetime.now()
        
        try:
            # Guardrail 1: Content validation
            is_valid, reason = self.guardrail.validate_query(query)
            if not is_valid:
                logger.warning(f"Blocked query: '{query}' | Reason: {reason}")
                return f"Query rejected: {reason}\n\nPlease rephrase your question to focus on AI/ML topics."
            
            # Guardrail 2: System readiness check
            if not self.hybrid_retriever or not self.llm:
                return "<System not fully initialized. Please restart the application.>"
            
            # Retrieve relevant documents
            logger.info(f"Processing query: '{query}'")
            results = self.hybrid_retriever.retrieve(query)
            for i, (doc, score) in enumerate(results[:3]):
                logger.info(f"Chunk {i+1} (score={score:.2f}): {doc.page_content[:100]}...")
            # Guardrail 3: Relevance check
            if not results:
                logger.info(f"No relevant documents found for: '{query}'")
                return ("I couldn't find relevant information in the research papers.\n\n"
                        "Please try rephrasing your question or ask about these topics:\n"
                        "- LLM and transformers\n"
                        "- Google Bard and beyond\n"
                        "- Diffusion Model and Generative AI for Images\n"
                        "- Reinforcement Learning")
            
            # Prepare context with source attribution
            # context = "\n\n".join([
            #     f"[Source: {doc.metadata.get('source', 'Unknown')} | Page {doc.metadata.get('page', 'N/A')}]\n{doc.page_content}"
            #     for doc, score in results
            # ])
            def format_page_number(page_meta):
                if isinstance(page_meta, int):
                    return str(page_meta + 1)  # Convert 0-indexed to 1-indexed
                return "N/A"
            context = "\n\n".join([
                f"[Source: {doc.metadata.get('source', 'Unknown')} | Page {format_page_number(doc.metadata.get('page'))}]\n{doc.page_content}"
                for doc, score in results
            ])
            
            # Build conversation history (last 3 exchanges)
            conversation_history = ""
            for human, ai in history[-3:]:
                conversation_history += f"Human: {human}\nAI: {ai}\n"
            
            # Generate response with context
            prompt = ChatPromptTemplate.from_messages([
                ("system", """You are a document assistant specialized in search and retrieval of relevant information from the context provided. 
                You MUST use ONLY the provided context to answer questions. If information isn't in the context, say you don't know. 
                Always cite sources when possible. Keep responses concise, accurate, and professional. 
                Never invent information or discuss topics outside given context."""),
                ("human", f"Conversation History:\n{conversation_history}\n\n"
                          f"Relevant Context (from Document):\n{context}\n\n"
                          f"Question: {query}\n\n"
                          f"Answer (cite sources):")
            ])
            
            response = self.llm.invoke(
                prompt.format_messages(),
                stop=["Human:", "AI:", "Question:", "Context:"]
            ).strip()
            
            # Guardrail 4: Response validation
            if len(response) < Config.MIN_RESPONSE_LENGTH:
                logger.warning(f"Short response filtered: '{response}'")
                return "I need more context to provide a complete answer. Could you clarify your question?"
            
            # Guardrail 5: Toxic content check (basic)
            if any(pattern.search(response.lower()) for pattern in self.guardrail.profanity_patterns):
                logger.warning("Generated toxic content filtered")
                return "I cannot provide that information due to content policies."
            
            # Log successful interaction
            processing_time = (datetime.now() - start_time).total_seconds()
            logger.info(f"Response generated in {processing_time:.2f}s | Relevance: {results[0][1]:.2f}")
            return response
            
        except Exception as e:
            logger.error(f"Error generating response: {str(e)}", exc_info=True)
            return "An error occurred while processing your request. Please try again with a different question."

# Initialize the RAG system
rag_system = RAGSystem()

# Gradio interface with Windows-friendly configuration
def chat_interface(query: str, history: List[Dict[str, str]]):
    if not query.strip():
        return "", history
    response = rag_system.generate_response(query, [(h["content"], a["content"]) for h, a in zip(history[::2], history[1::2])]) \
               if history else rag_system.generate_response(query, [])
    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": response})
    return "", history

# Create Gradio UI
with gr.Blocks(title="RAG Chatbot", theme=gr.themes.Default(primary_hue="blue")) as demo:
    gr.Markdown("""
    # RAG Chatbot
    Ask questions about Gen AI & Foundations of Machine Learning. 
    **Example queries:**  
    - "What is ERM?"  
    - "Explain precision and recall"  
    - "explain the key features of claude 2"
    - "what are the differences between claude 2 and gpt 3.5"    
    """)
    
    chatbot = gr.Chatbot(height=500, label="RAG Chatbot", type="messages")
    query_box = gr.Textbox(
        label="Ask a question about Gen AI & Foundations of Machine Learning",
        placeholder="Type your question here...",
        autofocus=True
    )
    clear_btn = gr.Button("Clear Chat")
    
    # Event handlers
    query_box.submit(
        fn=chat_interface,
        inputs=[query_box, chatbot],
        outputs=[query_box, chatbot],
        show_progress="full"
    )
    
    clear_btn.click(
        lambda: None, 
        None, 
        chatbot, 
        queue=False
    )
    
    # System status indicator
    with gr.Row():
        status = gr.Textbox(
            value="✅ System Ready" if rag_system.llm else "Limited Mode (No documents loaded)",
            label="System Status",
            interactive=False
        )

# Launch application
if __name__ == "__main__":
    logger.info("Starting Gradio interface...")
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
        show_error=True,
        show_api=False,
        favicon_path=os.path.join(os.path.dirname(__file__), "favicon.ico") if os.path.exists("favicon.ico") else None
    )