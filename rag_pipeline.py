"""
Complete RAG pipeline with LLM integration
"""
import os
from typing import List, Dict, Optional
import time
from openai import OpenAI

from retriever import Retriever
from cache_manager import CacheManager
from config import Config

class RAGPipeline:
    """Complete RAG pipeline combining retrieval and generation"""
    
    def __init__(
        self,
        retriever: Retriever,
        cache_manager: Optional[CacheManager] = None,
        llm_model: str = "gpt-3.5-turbo",
        temperature: float = 0.7,
        max_tokens: int = 1000,
        api_key: Optional[str] = None
    ):
        self.retriever = retriever
        self.cache_manager = cache_manager
        self.llm_model = llm_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Initialize OpenAI client
        api_key = api_key or os.getenv("OPENAI_API_KEY") or Config.OPENAI_API_KEY
        if api_key:
            self.client = OpenAI(api_key=api_key)
        else:
            self.client = None
            print("Warning: OpenAI API key not provided. LLM generation will be disabled.")
    
    def _format_context(self, retrieved_docs: List[Dict]) -> str:
        """Format retrieved documents as context"""
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            text = doc.get('text', '')
            if not text:
                continue
            context_parts.append(f"[Document {i}]\n{text}\n")
        return "\n".join(context_parts)
    
    def _generate_prompt(self, query: str, context: str) -> str:
        """Generate prompt for LLM"""
        prompt = f"""Based on the following context, please answer the question. If the answer cannot be found in the context, please say so.

Context:
{context}

Question: {query}

Answer:"""
        return prompt
    
    def query(
        self,
        query: str,
        k: int = 5,
        use_reranking: bool = True,
        use_llm: bool = True,
        return_context: bool = False
    ) -> Dict:
        """Query the RAG system"""
        start_time = time.time()
        
        # Check cache first
        if self.cache_manager:
            cached_result = self.cache_manager.get(query, prefix="rag_query")
            if cached_result:
                cached_result['from_cache'] = True
                return cached_result
        
        # Retrieve relevant documents
        retrieval_start = time.time()
        retrieved_docs = self.retriever.retrieve(query, k=k, use_reranking=use_reranking)
        retrieval_time = time.time() - retrieval_start
        
        # Format context
        context = self._format_context(retrieved_docs)
        
        # Generate answer using LLM
        answer = None
        llm_time = 0
        if use_llm and self.client:
            llm_start = time.time()
            try:
                prompt = self._generate_prompt(query, context)
                response = self.client.chat.completions.create(
                    model=self.llm_model,
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant that answers questions based on the provided context."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens
                )
                answer = response.choices[0].message.content
                llm_time = time.time() - llm_start
            except Exception as e:
                print(f"Error generating answer with LLM: {e}")
                answer = "Error generating answer."
        
        total_time = time.time() - start_time
        
        result = {
            'query': query,
            'answer': answer,
            'retrieved_documents': retrieved_docs,
            'context': context if return_context else None,
            'metrics': {
                'retrieval_time': retrieval_time,
                'llm_time': llm_time,
                'total_time': total_time,
                'num_retrieved': len(retrieved_docs)
            },
            'from_cache': False
        }
        
        # Cache result
        if self.cache_manager:
            self.cache_manager.set(query, result, prefix="rag_query")
        
        return result
    
    def batch_query(
        self,
        queries: List[str],
        k: int = 5,
        use_reranking: bool = True,
        use_llm: bool = True
    ) -> List[Dict]:
        """Batch query processing"""
        results = []
        for query in queries:
            result = self.query(query, k=k, use_reranking=use_reranking, use_llm=use_llm)
            results.append(result)
        return results

