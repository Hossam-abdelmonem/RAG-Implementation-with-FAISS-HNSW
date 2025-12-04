"""
Document processing and chunking pipeline
"""
import re
from typing import List, Dict, Optional
from pathlib import Path
import pandas as pd
from tqdm import tqdm
import json

class DocumentProcessor:
    """Processes documents into chunks for indexing"""
    
    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50, min_chunk_size: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        # Remove special characters but keep punctuation
        text = text.strip()
        return text
    
    def split_text(self, text: str) -> List[str]:
        """Split text into chunks with overlap"""
        if len(text) <= self.chunk_size:
            return [text] if len(text) >= self.min_chunk_size else []
        
        chunks = []
        start = 0
        
        while start < len(text):
            end = start + self.chunk_size
            
            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence endings
                sentence_end = max(
                    text.rfind('.', start, end),
                    text.rfind('!', start, end),
                    text.rfind('?', start, end),
                    text.rfind('\n', start, end)
                )
                
                if sentence_end > start:
                    end = sentence_end + 1
            
            chunk = text[start:end].strip()
            if len(chunk) >= self.min_chunk_size:
                chunks.append(chunk)
            
            # Move start position with overlap
            start = end - self.chunk_overlap
            if start >= len(text):
                break
        
        return chunks
    
    def process_document(self, doc_id: str, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """Process a single document into chunks"""
        cleaned_text = self.clean_text(text)
        chunks = self.split_text(cleaned_text)
        
        processed_chunks = []
        for idx, chunk in enumerate(chunks):
            chunk_data = {
                'chunk_id': f"{doc_id}_chunk_{idx}",
                'doc_id': doc_id,
                'text': chunk,
                'chunk_index': idx,
                'total_chunks': len(chunks),
                'metadata': metadata or {}
            }
            processed_chunks.append(chunk_data)
        
        return processed_chunks
    
    def process_file(self, file_path: Path) -> List[Dict]:
        """Process a file into chunks"""
        try:
            if file_path.suffix == '.txt':
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
            elif file_path.suffix == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    text = data.get('text', '') or data.get('content', '')
                    metadata = {k: v for k, v in data.items() if k not in ['text', 'content']}
            elif file_path.suffix == '.csv':
                df = pd.read_csv(file_path)
                # Combine all text columns
                text = ' '.join(df.astype(str).values.flatten())
                metadata = {'source': str(file_path)}
            else:
                # Try to read as text
                with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                    text = f.read()
                metadata = {'source': str(file_path)}
            
            doc_id = file_path.stem
            return self.process_document(doc_id, text, metadata)
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            return []
    
    def process_directory(self, directory: Path, file_pattern: str = "*.txt") -> List[Dict]:
        """Process all files in a directory"""
        all_chunks = []
        files = list(directory.glob(file_pattern))
        
        for file_path in tqdm(files, desc="Processing documents"):
            chunks = self.process_file(file_path)
            all_chunks.extend(chunks)
        
        return all_chunks
    
    def process_dataframe(self, df: pd.DataFrame, text_column: str, id_column: Optional[str] = None) -> List[Dict]:
        """Process a pandas DataFrame"""
        all_chunks = []
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing DataFrame"):
            doc_id = str(row[id_column]) if id_column and id_column in df.columns else f"doc_{idx}"
            text = str(row[text_column])
            metadata = {col: str(row[col]) for col in df.columns if col != text_column}
            
            chunks = self.process_document(doc_id, text, metadata)
            all_chunks.extend(chunks)
        
        return all_chunks

