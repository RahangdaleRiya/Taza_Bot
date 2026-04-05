"""
Fully Working RAG (Retrieval-Augmented Generation) Pipeline with FastAPI
===========================================================================
Architecture:
1. Document chunking (RecursiveCharacterTextSplitter)
2. Embeddings (Ollama: mxbai-embed-large:latest)
3. Vector store (FAISS - local)
4. Retrieval (top-k similarity search with threshold)
5. LLM (Ollama: llama3.2:latest)
6. Response (answer with confidence score)

Features:
- Similarity threshold filtering
- Confidence scoring
- Source attribution
- Error handling
- FastAPI REST API
"""

import os
import sys
import numpy as np
import faiss
from typing import List
from dotenv import load_dotenv

# LangChain imports
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

# FastAPI imports
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

# LLM integration
import requests
import json

# Load environment variables
load_dotenv()

# ==================== Configuration ====================
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
SIMILARITY_THRESHOLD = 0.6
CHUNK_SIZE = 500
CHUNK_OVERLAP = 70
EMBEDDING_MODEL = "mxbai-embed-large:latest"
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:latest")
TOP_K = 3

# ==================== Global Variables ====================
faiss_index = None
chunks = []
embeddings = []

# ==================== Data Models ====================
class QueryRequest(BaseModel):
    query: str
    top_k: int = TOP_K

class RAGResponse(BaseModel):
    answer: str
    sources: List[str]
    confidence: float
    retrieved_chunks: List[str]

# ==================== Utility Functions ====================
def get_embedding(text: str) -> np.ndarray:
    """Get embedding from Ollama embeddings API"""
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/embeddings",
            json={"model": EMBEDDING_MODEL, "prompt": text},
            timeout=30
        )
        response.raise_for_status()
        embedding = response.json().get("embedding")
        if not embedding:
            raise ValueError("No embedding returned from Ollama")
        return np.array(embedding, dtype=np.float32)
    except requests.exceptions.RequestException as e:
        print(f"❌ Error getting embedding from Ollama: {e}")
        raise
    except Exception as e:
        print(f"❌ Unexpected error in get_embedding: {e}")
        raise

def query_ollama(context: str, question: str) -> str:
    """Query Ollama LLM with context and question"""
    prompt = f"""Based on the following context, answer the question. 
If the answer is not in the context, say "I don't know".
Do not hallucinate or make up information.

Context:
{context}

Question: {question}

Answer:"""
    
    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": False,
                "temperature": 0.3
            },
            timeout=60
        )
        response.raise_for_status()
        result = response.json()
        return result.get("response", "Error: No response from LLM").strip()
    except requests.exceptions.RequestException as e:
        print(f"❌ Error querying Ollama LLM: {e}")
        return f"Error connecting to Ollama: {str(e)}"

def check_confidence(answer: str) -> float:
    """Calculate confidence score based on answer"""
    if not answer or "don't know" in answer.lower() or "cannot" in answer.lower():
        return 0.3
    elif "error" in answer.lower():
        return 0.2
    elif len(answer) < 50:
        return 0.5
    else:
        return 0.85

def retrieve_chunks(query: str, top_k: int = TOP_K) -> tuple[List[str], List[float]]:
    """Retrieve top-k similar chunks from vector store"""
    global faiss_index, chunks
    
    if not faiss_index or len(chunks) == 0:
        return [], []
    
    # Get query embedding from Ollama
    query_embedding = get_embedding(query).reshape(1, -1)
    
    # Search FAISS index
    distances, indices = faiss_index.search(query_embedding, min(top_k, len(chunks)))
    
    # Convert L2 distances to similarity scores (0-1 range)
    similarities = 1 / (1 + distances[0])
    
    retrieved_chunks = [chunks[i].page_content for i in indices[0] if i < len(chunks)]
    
    return retrieved_chunks, similarities.tolist()

# ==================== RAG Initialization ====================
def initialize_rag():
    """Initialize RAG pipeline with documents and vector store"""
    global faiss_index, chunks, embeddings
    
    print("\n" + "="*60)
    print("Initializing RAG Pipeline...")
    print("="*60)
    
    # Load documents from the rose information text file
    file_path = os.path.join(os.path.dirname(__file__), "rose_info.txt")
    if not os.path.exists(file_path):
        print(f"❌ Document file not found: {file_path}")
        sys.exit(1)

    with open(file_path, "r", encoding="utf-8") as f:
        docs = [f.read().strip()]

    # Chunk documents
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = []
    for idx, doc in enumerate(docs):
        chunk_list = splitter.split_text(doc)
        for chunk_text in chunk_list:
            chunks.append(Document(page_content=chunk_text))
        print(f"✓ Document {idx+1}: {len(chunk_list)} chunks")
    
    print(f"\n✓ Total documents chunked: {len(chunks)} chunks")
    
    # Generate embeddings
    print(f"\n🔄 Generating embeddings using: {EMBEDDING_MODEL}")
    embeddings_list = []
    for i, chunk in enumerate(chunks):
        try:
            emb = get_embedding(chunk.page_content)
            embeddings_list.append(emb)
            if (i + 1) % max(1, len(chunks) // 4) == 0:
                print(f"  Progress: {i+1}/{len(chunks)} embeddings generated")
        except Exception as e:
            print(f"❌ Error embedding chunk {i}: {e}")
            sys.exit(1)
    
    embeddings = np.array(embeddings_list, dtype=np.float32)
    print(f"✓ All embeddings generated (dimension: {embeddings.shape[1]})")
    
    # Create FAISS index
    dimension = embeddings.shape[1]
    faiss_index = faiss.IndexFlatL2(dimension)
    faiss_index.add(embeddings)
    print(f"✓ FAISS index created with {len(chunks)} vectors")
    
    print("="*60)
    print("✅ RAG Pipeline initialization complete!")
    print("="*60 + "\n")

# ==================== FastAPI Application ====================
app = FastAPI(
    title="RAG Pipeline API",
    description="Retrieval-Augmented Generation with Ollama",
    version="1.0.0"
)

@app.on_event("startup")
async def startup_event():
    """Initialize RAG on application startup"""
    try:
        initialize_rag()
    except Exception as e:
        print(f"❌ Failed to initialize RAG: {e}")
        sys.exit(1)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "chunks_loaded": len(chunks),
        "embedding_model": EMBEDDING_MODEL,
        "llm_model": LLM_MODEL
    }

@app.post("/query", response_model=RAGResponse)
async def rag_query(request: QueryRequest) -> RAGResponse:
    """
    Main RAG query endpoint
    
    Takes a query and returns:
    - answer: Generated answer from LLM
    - sources: Relevant text chunks
    - confidence: Confidence score (0-1)
    - retrieved_chunks: All retrieved chunks with scores
    """
    try:
        if not request.query or not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        # Retrieve relevant chunks
        retrieved_chunks, similarities = retrieve_chunks(request.query, request.top_k)
        
        if not retrieved_chunks:
            return RAGResponse(
                answer="I don't know - no relevant context found",
                sources=[],
                confidence=0.0,
                retrieved_chunks=[]
            )
        
        # Filter by similarity threshold
        filtered_chunks = [
            chunk for chunk, sim in zip(retrieved_chunks, similarities)
            if sim >= SIMILARITY_THRESHOLD
        ]
        
        if not filtered_chunks:
            return RAGResponse(
                answer="I don't know - no relevant context found",
                sources=[],
                confidence=0.0,
                retrieved_chunks=retrieved_chunks
            )
        
        # Prepare context
        context = "\n".join(filtered_chunks)
        
        # Query LLM
        answer = query_ollama(context, request.query)
        
        # Calculate confidence
        confidence = check_confidence(answer)
        
        return RAGResponse(
            answer=answer,
            sources=filtered_chunks[:2],  # Return top 2 sources
            confidence=confidence,
            retrieved_chunks=retrieved_chunks
        )
    
    except HTTPException:
        raise
    except Exception as e:
        print(f"❌ Error in /query endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "RAG Pipeline API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health (GET)",
            "query": "/query (POST)",
            "docs": "/docs (Swagger UI)",
            "redoc": "/redoc (ReDoc)"
        },
        "configuration": {
            "embedding_model": EMBEDDING_MODEL,
            "llm_model": LLM_MODEL,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "top_k": TOP_K
        }
    }

# ==================== Main ====================
if __name__ == "__main__":
    print("\n🚀 Starting RAG Pipeline API...")
    print(f"   Ollama URL: {OLLAMA_BASE_URL}")
    print(f"   Server: http://0.0.0.0:8000")
    print(f"   Docs: http://localhost:8000/docs\n")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)
       







    
    
    

    
    
    
    
    
    
    
    
    
    
    
