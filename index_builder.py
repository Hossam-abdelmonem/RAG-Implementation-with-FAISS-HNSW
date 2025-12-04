"""
Main script to build the FAISS-HNSW index from documents
"""
import argparse
from pathlib import Path
import json
from typing import List, Dict, Optional
import pandas as pd
from tqdm import tqdm

from config import Config
from document_processor import DocumentProcessor
from embedding_generator import EmbeddingGenerator
from faiss_indexer import FAISSIndexer
from retriever import Retriever

class IndexBuilder:
    """Builds and manages the FAISS-HNSW index"""
    
    def __init__(self):
        self.config = Config()
        self.processor = DocumentProcessor(
            chunk_size=self.config.CHUNK_SIZE,
            chunk_overlap=self.config.CHUNK_OVERLAP,
            min_chunk_size=self.config.MIN_CHUNK_SIZE
        )
        self.embedding_generator = EmbeddingGenerator(
            model_name=self.config.EMBEDDING_MODEL,
            device=self.config.EMBEDDING_DEVICE,
            batch_size=self.config.EMBEDDING_BATCH_SIZE
        )
        self.indexer = None
        self.retriever = None
    
    def build_from_directory(self, directory: Path, file_pattern: str = "*.txt"):
        """Build index from a directory of files"""
        print(f"Processing documents from {directory}")
        
        # Process documents
        chunks = self.processor.process_directory(directory, file_pattern)
        print(f"Processed {len(chunks)} chunks from documents")
        
        if not chunks:
            raise ValueError("No chunks found. Please check your input directory.")
        
        # Build index
        self._build_index(chunks)
    
    def build_from_dataframe(self, df: pd.DataFrame, text_column: str, id_column: Optional[str] = None):
        """Build index from a pandas DataFrame"""
        print(f"Processing DataFrame with {len(df)} rows")
        
        # Process documents
        chunks = self.processor.process_dataframe(df, text_column, id_column)
        print(f"Processed {len(chunks)} chunks from DataFrame")
        
        if not chunks:
            raise ValueError("No chunks found. Please check your DataFrame.")
        
        # Build index
        self._build_index(chunks)
    
    def build_from_list(self, documents: List[Dict[str, str]]):
        """Build index from a list of documents"""
        print(f"Processing {len(documents)} documents")
        
        all_chunks = []
        for doc in tqdm(documents, desc="Processing documents"):
            doc_id = doc.get('id', f"doc_{len(all_chunks)}")
            text = doc.get('text', '') or doc.get('content', '')
            metadata = {k: v for k, v in doc.items() if k not in ['id', 'text', 'content']}
            
            chunks = self.processor.process_document(doc_id, text, metadata)
            all_chunks.extend(chunks)
        
        print(f"Processed {len(all_chunks)} chunks from documents")
        
        if not all_chunks:
            raise ValueError("No chunks found. Please check your documents.")
        
        # Build index
        self._build_index(all_chunks)
    
    def _build_index(self, chunks: List[Dict]):
        """Internal method to build the index from chunks"""
        print("\n" + "="*50)
        print("Building FAISS-HNSW Index")
        print("="*50)
        
        # Extract texts
        texts = [chunk['text'] for chunk in chunks]
        
        # Generate embeddings in batches
        print("\nGenerating embeddings...")
        embeddings = self.embedding_generator.generate_embeddings(texts)
        print(f"Generated {len(embeddings)} embeddings with dimension {embeddings.shape[1]}")
        
        # Create indexer
        dimension = embeddings.shape[1]
        self.indexer = FAISSIndexer(
            dimension=dimension,
            metric=self.config.METRIC,
            hnsw_m=self.config.HNSW_M,
            hnsw_ef_construction=self.config.HNSW_EF_CONSTRUCTION,
            hnsw_ef_search=self.config.HNSW_EF_SEARCH
        )
        
        # Add vectors to index
        print("\nAdding vectors to index...")
        self.indexer.add_vectors(embeddings, metadata=chunks)
        
        # Create text cache for re-ranking
        text_cache = {chunk['chunk_id']: chunk['text'] for chunk in chunks}
        
        # Create retriever
        self.retriever = Retriever(
            indexer=self.indexer,
            embedding_generator=self.embedding_generator,
            rerank_model_name=self.config.RERANK_MODEL,
            rerank_batch_size=self.config.RERANK_BATCH_SIZE,
            top_k_initial=self.config.TOP_K_INITIAL,
            top_k_final=self.config.TOP_K_FINAL,
            rerank_top_k=self.config.RERANK_TOP_K
        )
        self.retriever.set_text_cache(text_cache)
        
        # Save index
        self.save_index()
        
        # Print statistics
        stats = self.indexer.get_stats()
        print("\n" + "="*50)
        print("Index Statistics")
        print("="*50)
        for key, value in stats.items():
            print(f"{key}: {value}")
    
    def save_index(self):
        """Save the index to disk"""
        index_path = self.config.INDEX_DIR / "faiss_index.idx"
        metadata_path = self.config.INDEX_DIR / "faiss_index.metadata.pkl"
        cache_path = self.config.INDEX_DIR / "text_cache.pkl"
        
        self.indexer.save(index_path, metadata_path)
        self.retriever.save_cache(cache_path)
        
        print(f"\nIndex saved to {index_path}")
        print(f"Metadata saved to {metadata_path}")
        print(f"Text cache saved to {cache_path}")
    
    def load_index(self):
        """Load the index from disk"""
        index_path = self.config.INDEX_DIR / "faiss_index.idx"
        metadata_path = self.config.INDEX_DIR / "faiss_index.metadata.pkl"
        cache_path = self.config.INDEX_DIR / "text_cache.pkl"
        
        if not index_path.exists():
            raise FileNotFoundError(f"Index not found at {index_path}. Please build the index first.")
        
        # Create indexer with correct dimension
        self.indexer = FAISSIndexer(
            dimension=self.config.DIMENSION,
            metric=self.config.METRIC,
            hnsw_m=self.config.HNSW_M,
            hnsw_ef_construction=self.config.HNSW_EF_CONSTRUCTION,
            hnsw_ef_search=self.config.HNSW_EF_SEARCH
        )
        
        # Load index
        self.indexer.load(index_path, metadata_path)
        
        # Create retriever
        self.retriever = Retriever(
            indexer=self.indexer,
            embedding_generator=self.embedding_generator,
            rerank_model_name=self.config.RERANK_MODEL,
            rerank_batch_size=self.config.RERANK_BATCH_SIZE,
            top_k_initial=self.config.TOP_K_INITIAL,
            top_k_final=self.config.TOP_K_FINAL,
            rerank_top_k=self.config.RERANK_TOP_K
        )
        
        # Load text cache
        self.retriever.load_cache(cache_path)
        
        print(f"Index loaded from {index_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS-HNSW index from documents")
    parser.add_argument("--input", type=str, required=True, help="Input directory or file path")
    parser.add_argument("--pattern", type=str, default="*.txt", help="File pattern for directory input")
    parser.add_argument("--csv", action="store_true", help="Input is a CSV file")
    parser.add_argument("--text-column", type=str, default="text", help="Text column name for CSV")
    parser.add_argument("--id-column", type=str, help="ID column name for CSV")
    
    args = parser.parse_args()
    
    builder = IndexBuilder()
    
    input_path = Path(args.input)
    
    if args.csv or input_path.suffix == '.csv':
        # Load CSV
        df = pd.read_csv(input_path)
        builder.build_from_dataframe(df, args.text_column, args.id_column)
    elif input_path.is_dir():
        # Process directory
        builder.build_from_directory(input_path, args.pattern)
    else:
        # Single file
        builder.build_from_directory(input_path.parent, input_path.name)

