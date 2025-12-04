"""
Main script to run the RAG system
"""
import argparse
from pathlib import Path
import json

from config import Config
from index_builder import IndexBuilder
from cache_manager import CacheManager
from rag_pipeline import RAGPipeline

def main():
    parser = argparse.ArgumentParser(description="RAG System with FAISS-HNSW")
    parser.add_argument("--query", type=str, help="Single query to process")
    parser.add_argument("--queries-file", type=str, help="File with queries (one per line)")
    parser.add_argument("--interactive", action="store_true", help="Interactive mode")
    parser.add_argument("--k", type=int, default=5, help="Number of documents to retrieve")
    parser.add_argument("--no-rerank", action="store_true", help="Disable re-ranking")
    parser.add_argument("--no-llm", action="store_true", help="Disable LLM generation")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild index before querying")
    parser.add_argument("--input", type=str, help="Input directory for building index")
    
    args = parser.parse_args()
    
    config = Config()
    builder = IndexBuilder()
    
    # Build or load index
    if args.rebuild_index or not (config.INDEX_DIR / "faiss_index.idx").exists():
        if args.input:
            print("Building index...")
            input_path = Path(args.input)
            if input_path.is_dir():
                builder.build_from_directory(input_path)
            else:
                builder.build_from_directory(input_path.parent, input_path.name)
        else:
            print("Error: --input required for building index")
            return
    else:
        print("Loading existing index...")
        builder.load_index()
    
    # Initialize cache manager
    cache_manager = CacheManager(
        enable_cache=config.ENABLE_CACHE,
        cache_dir=config.CACHE_DIR,
        use_redis=False,  # Set to True if Redis is available
        ttl=config.CACHE_TTL
    )
    
    # Initialize RAG pipeline
    rag = RAGPipeline(
        retriever=builder.retriever,
        cache_manager=cache_manager,
        llm_model=config.LLM_MODEL,
        temperature=config.LLM_TEMPERATURE,
        max_tokens=config.LLM_MAX_TOKENS
    )
    
    # Process queries
    if args.interactive:
        print("\n" + "="*50)
        print("Interactive RAG System")
        print("Type 'exit' to quit")
        print("="*50 + "\n")
        
        while True:
            query = input("Query: ").strip()
            if query.lower() in ['exit', 'quit', 'q']:
                break
            
            if not query:
                continue
            
            result = rag.query(
                query,
                k=args.k,
                use_reranking=not args.no_rerank,
                use_llm=not args.no_llm
            )
            
            print("\n" + "-"*50)
            if result['answer']:
                print(f"Answer: {result['answer']}")
            print(f"\nRetrieved {len(result['retrieved_documents'])} documents")
            print(f"Total time: {result['metrics']['total_time']:.3f}s")
            print(f"  - Retrieval: {result['metrics']['retrieval_time']:.3f}s")
            if result['metrics']['llm_time'] > 0:
                print(f"  - LLM: {result['metrics']['llm_time']:.3f}s")
            if result.get('from_cache'):
                print("  - (from cache)")
            print("-"*50 + "\n")
    
    elif args.query:
        result = rag.query(
            args.query,
            k=args.k,
            use_reranking=not args.no_rerank,
            use_llm=not args.no_llm
        )
        
        print("\n" + "="*50)
        print("Query:", args.query)
        print("="*50)
        if result['answer']:
            print(f"\nAnswer: {result['answer']}")
        print(f"\nMetrics:")
        print(f"  - Retrieved documents: {result['metrics']['num_retrieved']}")
        print(f"  - Total time: {result['metrics']['total_time']:.3f}s")
        print(f"  - Retrieval time: {result['metrics']['retrieval_time']:.3f}s")
        if result['metrics']['llm_time'] > 0:
            print(f"  - LLM time: {result['metrics']['llm_time']:.3f}s")
        if result.get('from_cache'):
            print("  - Result from cache")
    
    elif args.queries_file:
        queries_path = Path(args.queries_file)
        with open(queries_path, 'r') as f:
            queries = [line.strip() for line in f if line.strip()]
        
        results = rag.batch_query(
            queries,
            k=args.k,
            use_reranking=not args.no_rerank,
            use_llm=not args.no_llm
        )
        
        # Save results
        output_path = queries_path.with_suffix('.results.json')
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nProcessed {len(queries)} queries")
        print(f"Results saved to {output_path}")
        
        # Print summary
        total_time = sum(r['metrics']['total_time'] for r in results)
        avg_time = total_time / len(results) if results else 0
        print(f"Average query time: {avg_time:.3f}s")
    
    else:
        print("Please provide --query, --queries-file, or --interactive")

if __name__ == "__main__":
    main()

