"""
FAISS-HNSW indexing system with optimized parameters
"""
import faiss
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
import pickle
import json
from tqdm import tqdm

class FAISSIndexer:
    """FAISS-HNSW indexer for efficient similarity search"""
    
    def __init__(
        self,
        dimension: int,
        metric: str = "cosine",
        hnsw_m: int = 64,
        hnsw_ef_construction: int = 200,
        hnsw_ef_search: int = 100
    ):
        self.dimension = dimension
        self.metric = metric
        self.hnsw_m = hnsw_m
        self.hnsw_ef_construction = hnsw_ef_construction
        self.hnsw_ef_search = hnsw_ef_search
        self.index = None
        self.metadata = []  # Store metadata for each indexed vector
        self._build_index()
    
    def _build_index(self):
        """Build the FAISS-HNSW index"""
        # Create index factory string based on metric
        if self.metric == "cosine":
            # For cosine similarity, we use InnerProduct with normalized vectors
            index_factory = f"HNSW{self.hnsw_m}"
            self.index = faiss.index_factory(self.dimension, index_factory)
            # Set ef_construction parameter
            self.index.hnsw.efConstruction = self.hnsw_ef_construction
        elif self.metric == "l2":
            index_factory = f"HNSW{self.hnsw_m}"
            self.index = faiss.index_factory(self.dimension, index_factory, faiss.METRIC_L2)
            self.index.hnsw.efConstruction = self.hnsw_ef_construction
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")
        
        print(f"Created FAISS-HNSW index: {index_factory}, dimension={self.dimension}, M={self.hnsw_m}, ef_construction={self.hnsw_ef_construction}")
    
    def add_vectors(
        self,
        vectors: np.ndarray,
        metadata: Optional[List[dict]] = None,
        normalize: bool = True
    ):
        """Add vectors to the index"""
        if vectors.shape[1] != self.dimension:
            raise ValueError(f"Vector dimension {vectors.shape[1]} doesn't match index dimension {self.dimension}")
        
        # Normalize for cosine similarity
        if self.metric == "cosine" and normalize:
            faiss.normalize_L2(vectors)
        
        # Add vectors to index
        self.index.add(vectors.astype('float32'))
        
        # Store metadata
        if metadata:
            self.metadata.extend(metadata)
        else:
            # Create default metadata
            start_idx = len(self.metadata)
            for i in range(len(vectors)):
                self.metadata.append({
                    'index': start_idx + i,
                    'chunk_id': f'vector_{start_idx + i}'
                })
        
        print(f"Added {len(vectors)} vectors to index. Total vectors: {self.index.ntotal}")
    
    def search(
        self,
        query_vector: np.ndarray,
        k: int = 10,
        normalize: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Search for similar vectors"""
        if self.index is None or self.index.ntotal == 0:
            raise ValueError("Index is empty or not initialized")
        
        # Ensure query vector is 2D
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        
        if query_vector.shape[1] != self.dimension:
            raise ValueError(f"Query dimension {query_vector.shape[1]} doesn't match index dimension {self.dimension}")
        
        # Normalize for cosine similarity
        if self.metric == "cosine" and normalize:
            faiss.normalize_L2(query_vector)
        
        # Set ef_search parameter for HNSW
        self.index.hnsw.efSearch = self.hnsw_ef_search
        
        # Search
        distances, indices = self.index.search(query_vector.astype('float32'), k)
        
        return distances[0], indices[0]
    
    def batch_search(
        self,
        query_vectors: np.ndarray,
        k: int = 10,
        normalize: bool = True
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch search for multiple queries"""
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.reshape(1, -1)
        
        if query_vectors.shape[1] != self.dimension:
            raise ValueError(f"Query dimension {query_vectors.shape[1]} doesn't match index dimension {self.dimension}")
        
        # Normalize for cosine similarity
        if self.metric == "cosine" and normalize:
            faiss.normalize_L2(query_vectors)
        
        # Set ef_search parameter
        self.index.hnsw.efSearch = self.hnsw_ef_search
        
        # Batch search
        distances, indices = self.index.search(query_vectors.astype('float32'), k)
        
        return distances, indices
    
    def get_metadata(self, indices: np.ndarray) -> List[dict]:
        """Get metadata for given indices"""
        return [self.metadata[idx] for idx in indices if 0 <= idx < len(self.metadata)]
    
    def save(self, index_path: Path, metadata_path: Optional[Path] = None):
        """Save index and metadata to disk"""
        if self.index is None:
            raise ValueError("Index is not initialized")
        
        # Save FAISS index
        faiss.write_index(self.index, str(index_path))
        print(f"Saved FAISS index to {index_path}")
        
        # Save metadata
        if metadata_path is None:
            metadata_path = index_path.with_suffix('.metadata.pkl')
        
        with open(metadata_path, 'wb') as f:
            pickle.dump(self.metadata, f)
        print(f"Saved metadata to {metadata_path}")
    
    def load(self, index_path: Path, metadata_path: Optional[Path] = None):
        """Load index and metadata from disk"""
        # Load FAISS index
        self.index = faiss.read_index(str(index_path))
        print(f"Loaded FAISS index from {index_path}. Total vectors: {self.index.ntotal}")
        
        # Update dimension from loaded index
        self.dimension = self.index.d
        
        # Load metadata
        if metadata_path is None:
            metadata_path = index_path.with_suffix('.metadata.pkl')
        
        if metadata_path.exists():
            with open(metadata_path, 'rb') as f:
                self.metadata = pickle.load(f)
            print(f"Loaded metadata from {metadata_path}. Total metadata entries: {len(self.metadata)}")
        else:
            print(f"Warning: Metadata file not found at {metadata_path}")
            self.metadata = []
    
    def get_stats(self) -> dict:
        """Get index statistics"""
        if self.index is None:
            return {"status": "not_initialized"}
        
        return {
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "metric": self.metric,
            "hnsw_m": self.hnsw_m,
            "hnsw_ef_construction": self.hnsw_ef_construction,
            "hnsw_ef_search": self.hnsw_ef_search,
            "metadata_count": len(self.metadata)
        }

