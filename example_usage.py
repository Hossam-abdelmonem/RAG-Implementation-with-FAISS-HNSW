"""
Example usage of the RAG system
"""
from pathlib import Path
from index_builder import IndexBuilder
from cache_manager import CacheManager
from rag_pipeline import RAGPipeline
from config import Config

def example_build_index():
    """Example: Build index from documents"""
    print("="*50)
    print("Example: Building Index")
    print("="*50)
    
    builder = IndexBuilder()
    
    # Option 1: Build from directory
    data_dir = Path("./data")
    if data_dir.exists():
        builder.build_from_directory(data_dir, file_pattern="*.txt")
    else:
        print(f"Data directory not found at {data_dir}")
        print("Creating sample data...")
        create_sample_data()
        builder.build_from_directory(data_dir, file_pattern="*.txt")
    
    print("\nIndex built successfully!")

def example_query():
    """Example: Query the RAG system"""
    print("="*50)
    print("Example: Querying RAG System")
    print("="*50)
    
    builder = IndexBuilder()
    builder.load_index()
    
    # Initialize cache
    config = Config()
    cache_manager = CacheManager(
        enable_cache=True,
        cache_dir=config.CACHE_DIR
    )
    
    # Initialize RAG pipeline
    rag = RAGPipeline(
        retriever=builder.retriever,
        cache_manager=cache_manager
    )
    
    # Query
    query = "What is machine learning?"
    result = rag.query(query, k=5)
    
    print(f"\nQuery: {query}")
    print(f"Answer: {result['answer']}")
    print(f"\nRetrieved {len(result['retrieved_documents'])} documents")
    print(f"Total time: {result['metrics']['total_time']:.3f}s")
    
    # Show retrieved documents
    print("\nTop retrieved documents:")
    for i, doc in enumerate(result['retrieved_documents'][:3], 1):
        print(f"\n{i}. Score: {doc.get('final_score', doc.get('score', 0)):.4f}")
        text = doc.get('text', '')[:200]
        print(f"   Text: {text}...")

def create_sample_data():
    """Create sample data for testing"""
    data_dir = Path("./data")
    data_dir.mkdir(exist_ok=True)
    
    sample_docs = [
        {
            "filename": "ml_intro.txt",
            "content": """
            Machine Learning is a subset of artificial intelligence that focuses on 
            the development of algorithms and statistical models that enable computer 
            systems to improve their performance on a specific task through experience, 
            without being explicitly programmed. Machine learning algorithms build 
            mathematical models based on training data to make predictions or decisions.
            """
        },
        {
            "filename": "deep_learning.txt",
            "content": """
            Deep Learning is a subset of machine learning that uses neural networks 
            with multiple layers (hence "deep") to model and understand complex patterns 
            in data. Deep learning has revolutionized fields such as computer vision, 
            natural language processing, and speech recognition. It is particularly 
            effective when dealing with large amounts of data.
            """
        },
        {
            "filename": "nlp.txt",
            "content": """
            Natural Language Processing (NLP) is a branch of artificial intelligence 
            that helps computers understand, interpret, and manipulate human language. 
            NLP combines computational linguistics with statistical, machine learning, 
            and deep learning models. Applications include machine translation, 
            sentiment analysis, chatbots, and information extraction.
            """
        }
    ]
    
    for doc in sample_docs:
        file_path = data_dir / doc["filename"]
        with open(file_path, 'w') as f:
            f.write(doc["content"].strip())
    
    print(f"Created {len(sample_docs)} sample documents in {data_dir}")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "build":
            example_build_index()
        elif sys.argv[1] == "query":
            example_query()
        else:
            print("Usage: python example_usage.py [build|query]")
    else:
        # Run both examples
        example_build_index()
        print("\n")
        example_query()

