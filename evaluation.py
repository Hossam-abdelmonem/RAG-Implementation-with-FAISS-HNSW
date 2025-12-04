"""
Evaluation metrics and performance monitoring
"""
import time
from typing import List, Dict, Tuple, Optional
import numpy as np
from tqdm import tqdm

class Evaluator:
    """Evaluates retrieval accuracy and latency"""
    
    def __init__(self, retriever, ground_truth: Optional[Dict[str, List[str]]] = None):
        self.retriever = retriever
        self.ground_truth = ground_truth or {}
    
    def evaluate_retrieval(
        self,
        queries: List[str],
        k: int = 10,
        use_reranking: bool = True
    ) -> Dict:
        """Evaluate retrieval performance"""
        results = []
        latencies = []
        
        for query in tqdm(queries, desc="Evaluating retrieval"):
            start_time = time.time()
            retrieved = self.retriever.retrieve(query, k=k, use_reranking=use_reranking)
            latency = time.time() - start_time
            latencies.append(latency)
            
            # Calculate accuracy if ground truth available
            accuracy = None
            if query in self.ground_truth:
                retrieved_ids = [doc.get('chunk_id', '') for doc in retrieved]
                relevant_ids = set(self.ground_truth[query])
                retrieved_set = set(retrieved_ids)
                
                # Precision@K
                if retrieved_set:
                    precision = len(retrieved_set & relevant_ids) / len(retrieved_set)
                else:
                    precision = 0.0
                
                # Recall@K
                if relevant_ids:
                    recall = len(retrieved_set & relevant_ids) / len(relevant_ids)
                else:
                    recall = 0.0
                
                # F1 score
                if precision + recall > 0:
                    f1 = 2 * (precision * recall) / (precision + recall)
                else:
                    f1 = 0.0
                
                accuracy = {
                    'precision': precision,
                    'recall': recall,
                    'f1': f1
                }
            
            results.append({
                'query': query,
                'num_retrieved': len(retrieved),
                'latency': latency,
                'accuracy': accuracy
            })
        
        # Calculate statistics
        avg_latency = np.mean(latencies)
        p50_latency = np.percentile(latencies, 50)
        p95_latency = np.percentile(latencies, 95)
        p99_latency = np.percentile(latencies, 99)
        
        avg_precision = None
        avg_recall = None
        avg_f1 = None
        
        if any(r['accuracy'] for r in results):
            accuracies = [r['accuracy'] for r in results if r['accuracy']]
            avg_precision = np.mean([a['precision'] for a in accuracies])
            avg_recall = np.mean([a['recall'] for a in accuracies])
            avg_f1 = np.mean([a['f1'] for a in accuracies])
        
        return {
            'results': results,
            'statistics': {
                'avg_latency': avg_latency,
                'p50_latency': p50_latency,
                'p95_latency': p95_latency,
                'p99_latency': p99_latency,
                'avg_precision': avg_precision,
                'avg_recall': avg_recall,
                'avg_f1': avg_f1,
                'total_queries': len(queries)
            }
        }
    
    def compare_with_without_reranking(
        self,
        queries: List[str],
        k: int = 10
    ) -> Dict:
        """Compare performance with and without re-ranking"""
        print("Evaluating with re-ranking...")
        with_rerank = self.evaluate_retrieval(queries, k=k, use_reranking=True)
        
        print("Evaluating without re-ranking...")
        without_rerank = self.evaluate_retrieval(queries, k=k, use_reranking=False)
        
        # Calculate improvements
        latency_reduction = (
            (without_rerank['statistics']['avg_latency'] - with_rerank['statistics']['avg_latency']) /
            without_rerank['statistics']['avg_latency'] * 100
        )
        
        accuracy_improvement = None
        if (with_rerank['statistics']['avg_f1'] and 
            without_rerank['statistics']['avg_f1']):
            accuracy_improvement = (
                (with_rerank['statistics']['avg_f1'] - without_rerank['statistics']['avg_f1']) /
                without_rerank['statistics']['avg_f1'] * 100
            )
        
        return {
            'with_reranking': with_rerank,
            'without_reranking': without_rerank,
            'improvements': {
                'latency_reduction_pct': latency_reduction,
                'accuracy_improvement_pct': accuracy_improvement
            }
        }

