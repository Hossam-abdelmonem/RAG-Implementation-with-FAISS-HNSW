"""
Configuration file for RAG system with FAISS-HNSW
"""
import os
from pathlib import Path
from typing import Optional

class Config:
    """Configuration settings for the RAG system"""
    
    # Paths
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    INDEX_DIR = BASE_DIR / "indices"
    CACHE_DIR = BASE_DIR / "cache"
    
    # FAISS-HNSW Parameters (optimized for 150K+ documents)
    HNSW_M = 64  # Number of bi-directional links (higher = more accurate, slower)
    HNSW_EF_CONSTRUCTION = 200  # Size of dynamic candidate list during construction
    HNSW_EF_SEARCH = 100  # Size of dynamic candidate list during search (higher = more accurate)
    DIMENSION = 384  # Embedding dimension (sentence-transformers all-MiniLM-L6-v2)
    
    # Embedding Model
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_BATCH_SIZE = 32
    EMBEDDING_DEVICE = "cpu"  # Change to "cuda" if GPU available
    
    # Document Processing
    CHUNK_SIZE = 512  # Characters per chunk
    CHUNK_OVERLAP = 50  # Overlap between chunks
    MIN_CHUNK_SIZE = 100  # Minimum chunk size
    
    # Retrieval Parameters
    TOP_K_INITIAL = 50  # Initial retrieval from FAISS
    TOP_K_FINAL = 10  # Final results after re-ranking
    RERANK_TOP_K = 20  # Top K to re-rank
    
    # Re-ranking Model (for accuracy boost)
    RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    RERANK_BATCH_SIZE = 16
    
    # Caching (for latency reduction)
    ENABLE_CACHE = True
    CACHE_TTL = 3600  # Cache TTL in seconds (1 hour)
    REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
    REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
    REDIS_DB = int(os.getenv("REDIS_DB", 0))
    
    # LLM Settings
    LLM_MODEL = "gpt-3.5-turbo"  # or "gpt-4", "gpt-4-turbo"
    LLM_TEMPERATURE = 0.7
    LLM_MAX_TOKENS = 1000
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    
    # Performance Optimization
    ENABLE_BATCH_PROCESSING = True
    NUM_WORKERS = 4  # For parallel processing
    USE_GPU = False  # Set to True if GPU available
    
    # Index Settings
    INDEX_TYPE = "HNSW"  # FAISS index type
    METRIC = "cosine"  # Distance metric: "cosine", "l2", "inner_product"
    
    # Create directories
    DATA_DIR.mkdir(exist_ok=True)
    INDEX_DIR.mkdir(exist_ok=True)
    CACHE_DIR.mkdir(exist_ok=True)

