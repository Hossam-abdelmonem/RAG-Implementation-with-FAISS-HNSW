"""
Embedding generation with batch processing for efficiency
"""
import numpy as np
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
import torch
from tqdm import tqdm
import joblib
from pathlib import Path

class EmbeddingGenerator:
    """Generates embeddings for documents using sentence transformers"""
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        batch_size: int = 32
    ):
        self.model_name = model_name
        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.batch_size = batch_size
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the embedding model"""
        print(f"Loading embedding model: {self.model_name} on {self.device}")
        self.model = SentenceTransformer(self.model_name, device=self.device)
        print(f"Model loaded successfully. Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
    
    def generate_embeddings(
        self,
        texts: List[str],
        show_progress: bool = True,
        normalize: bool = True
    ) -> np.ndarray:
        """Generate embeddings for a list of texts"""
        if not texts:
            return np.array([])
        
        # Batch processing for efficiency
        embeddings = []
        
        iterator = range(0, len(texts), self.batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Generating embeddings")
        
        for i in iterator:
            batch = texts[i:i + self.batch_size]
            batch_embeddings = self.model.encode(
                batch,
                convert_to_numpy=True,
                normalize_embeddings=normalize,
                show_progress_bar=False
            )
            embeddings.append(batch_embeddings)
        
        embeddings = np.vstack(embeddings)
        return embeddings
    
    def generate_embedding(self, text: str, normalize: bool = True) -> np.ndarray:
        """Generate embedding for a single text"""
        embedding = self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=normalize
        )
        return embedding
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings"""
        return self.model.get_sentence_embedding_dimension()
    
    def save_model(self, path: Path):
        """Save the model to disk"""
        self.model.save(str(path))
    
    @staticmethod
    def load_model(path: Path, device: str = "cpu"):
        """Load a saved model"""
        model = SentenceTransformer(str(path), device=device)
        return EmbeddingGenerator(
            model_name=str(path),
            device=device,
            batch_size=32
        )

