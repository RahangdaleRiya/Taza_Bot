# RAG Pipeline with FastAPI and Ollama

## Overview

This repository implements a fully functional **Retrieval-Augmented Generation (RAG)** pipeline using FastAPI, Ollama for embeddings and language models, and FAISS for vector storage. The system is designed to provide accurate, context-grounded answers to user queries by retrieving relevant information from a knowledge base and generating responses using a large language model.

The pipeline processes a single document (`rose_info.txt`) containing comprehensive information about roses, chunks it into manageable pieces, generates embeddings, stores them in a vector database, and enables semantic search with confidence scoring.

## Architecture

```
User Query → FastAPI Endpoint → Embedding Generation (Ollama) → Vector Search (FAISS) →
Similarity Filtering → Context Preparation → LLM Generation (Ollama) → Response with Confidence
```

### Key Components

1. **Document Processing**
   - Loads text from `rose_info.txt`
   - Splits into chunks using `RecursiveCharacterTextSplitter` (chunk size: 500, overlap: 70)
   - Creates `Document` objects for processing

2. **Embedding Generation**
   - Uses Ollama's `mxbai-embed-large:latest` model
   - Generates vector embeddings for each text chunk
   - Handles API calls with error management

3. **Vector Storage**
   - Employs FAISS (Facebook AI Similarity Search) for efficient similarity search
   - Uses L2 distance metric for vector comparison
   - Stores embeddings in an in-memory index

4. **Retrieval System**
   - Performs semantic search on user queries
   - Retrieves top-k similar chunks (default: 3)
   - Applies similarity threshold filtering (0.6) to ensure relevance

5. **Language Model Integration**
   - Uses Ollama's `llama3.2:latest` model for answer generation
   - Implements prompt engineering with context grounding
   - Includes guardrails to prevent hallucination

6. **API Layer**
   - Built with FastAPI for high-performance REST API
   - Provides endpoints for health checks, queries, and documentation
   - Includes automatic API documentation via Swagger UI

7. **Confidence Scoring**
   - Evaluates answer quality based on content and length
   - Returns confidence scores (0.0 to 1.0) with responses
   - Filters out low-confidence answers

## Setup Instructions

### Prerequisites
- Python 3.12+
- Ollama installed and running
- Required models downloaded

### Installation

1. **Clone and navigate to the repository:**
   ```bash
   cd /path/to/bot
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Install Ollama models:**
   ```bash
   ollama pull mxbai-embed-large:latest
   ollama pull llama3.2:latest
   ```

4. **Start Ollama server:**
   ```bash
   ollama serve
   ```

5. **Run the application:**
   ```bash
   python main.py
   ```

The API will be available at `http://localhost:8000` with interactive documentation at `http://localhost:8000/docs`.

## API Endpoints

### GET /health
Returns system status and configuration information.

**Response:**
```json
{
  "status": "healthy",
  "chunks_loaded": 5,
  "embedding_model": "mxbai-embed-large:latest",
  "llm_model": "llama3.2:latest"
}
```

### POST /query
Main query endpoint for RAG-based question answering.

**Request Body:**
```json
{
  "query": "What are the symbolic meanings of different rose colors?",
  "top_k": 3
}
```

**Response:**
```json
{
  "answer": "Red roses symbolize romantic love and passion, white roses represent purity and innocence, yellow roses often convey friendship or joy, pink roses may express gratitude or admiration, and orange roses can suggest enthusiasm or desire.",
  "sources": [
    "Beyond horticulture, roses carry deep symbolic meanings. In many cultures, red roses symbolize romantic love and passion. White roses represent purity and innocence, while yellow roses often convey friendship or joy."
  ],
  "confidence": 0.85,
  "retrieved_chunks": [
    "Beyond horticulture, roses carry deep symbolic meanings...",
    "Roses appear in art, literature, and ceremonies worldwide...",
    "The fragrance of roses is one of their most treasured features..."
  ]
}
```

### GET /
Root endpoint providing API information and configuration.

## Query Examples

Here are three example queries demonstrating the system's capabilities:

### Example 1: Symbolic Meanings
**Query:** "What do different colors of roses symbolize?"

**Expected Response:**
```json
{
  "answer": "Different colors of roses carry distinct symbolic meanings: red roses symbolize romantic love and passion, white roses represent purity and innocence, yellow roses often convey friendship or joy, pink roses may express gratitude, admiration, or grace, and orange roses can suggest enthusiasm or desire.",
  "sources": ["Beyond horticulture, roses carry deep symbolic meanings..."],
  "confidence": 0.85,
  "retrieved_chunks": [...]
}
```

### Example 2: Practical Uses
**Query:** "What are the main uses of rose hips?"

**Expected Response:**
```json
{
  "answer": "Rose hips are rich in vitamin C and antioxidants, making them valuable for immune support and skin health. They are commonly used in teas, jams, syrups, and dietary supplements. Traditional herbal medicine employs rose hips for their nutritional benefits.",
  "sources": ["Roses also have practical uses. Rose hips, the fruit produced after the flower fades..."],
  "confidence": 0.85,
  "retrieved_chunks": [...]
}
```

### Example 3: Cultivation Requirements
**Query:** "How should roses be grown successfully?"

**Expected Response:**
```json
{
  "answer": "Roses thrive in temperate climates with well-drained soil and full sun. They benefit from regular pruning, fertilization, and adequate water. Many varieties are grafted onto hardy rootstocks for better disease resistance. Proper spacing, air circulation, and sanitation help prevent common diseases like black spot and powdery mildew.",
  "sources": ["Roses are woody perennial shrubs or climbers... Growing roses successfully requires attention to disease prevention..."],
  "confidence": 0.85,
  "retrieved_chunks": [...]
}
```

## Configuration

The system can be configured via environment variables:

- `OLLAMA_BASE_URL`: Ollama server URL (default: "http://localhost:11434")
- `LLM_MODEL`: Language model to use (default: "llama3.2:latest")
- `SIMILARITY_THRESHOLD`: Minimum similarity score for retrieval (default: 0.6)
- `CHUNK_SIZE`: Text chunk size in characters (default: 500)
- `CHUNK_OVERLAP`: Overlap between chunks (default: 70)
- `TOP_K`: Number of chunks to retrieve (default: 3)

## Dependencies

- **fastapi**: Web framework for API development
- **uvicorn**: ASGI server for FastAPI
- **pydantic**: Data validation and serialization
- **python-dotenv**: Environment variable management
- **langchain**: Text processing and document handling
- **langchain-community**: Additional LangChain components
- **faiss-cpu**: Vector similarity search library
- **numpy**: Numerical computing
- **requests**: HTTP client for Ollama API calls

## Error Handling

The system includes comprehensive error handling:
- API connection failures with Ollama
- Missing or invalid document files
- Empty or malformed queries
- Embedding generation errors
- LLM response failures

All errors are logged and return appropriate HTTP status codes with descriptive messages.

## Performance Considerations

- Embeddings are generated once during startup and cached in memory
- FAISS provides efficient similarity search with sub-linear time complexity
- Chunking strategy balances context preservation with retrieval granularity
- Similarity threshold prevents irrelevant information from being passed to the LLM

This implementation demonstrates a production-ready RAG system suitable for knowledge base question-answering applications.
