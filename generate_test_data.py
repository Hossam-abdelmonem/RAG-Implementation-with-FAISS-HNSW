"""
Generate test data for benchmarking the RAG system
"""
import random
import json
from pathlib import Path
from tqdm import tqdm

def generate_document(topic: str, doc_id: int) -> str:
    """Generate a sample document about a topic"""
    templates = {
        "machine_learning": [
            "Machine learning is a powerful subset of artificial intelligence that enables systems to learn from data.",
            "Supervised learning uses labeled data to train models that can make predictions on new data.",
            "Unsupervised learning finds patterns in data without explicit labels or guidance.",
            "Deep learning uses neural networks with multiple layers to model complex relationships.",
            "Reinforcement learning trains agents through interaction with an environment and rewards."
        ],
        "natural_language_processing": [
            "Natural language processing enables computers to understand and process human language.",
            "Tokenization breaks text into individual words or subwords for processing.",
            "Named entity recognition identifies people, places, and organizations in text.",
            "Sentiment analysis determines the emotional tone of text, whether positive or negative.",
            "Machine translation converts text from one language to another automatically."
        ],
        "computer_vision": [
            "Computer vision enables machines to interpret and understand visual information from images.",
            "Image classification categorizes images into predefined classes or categories.",
            "Object detection identifies and locates multiple objects within an image.",
            "Semantic segmentation assigns a class label to every pixel in an image.",
            "Convolutional neural networks are particularly effective for image processing tasks."
        ],
        "data_science": [
            "Data science combines statistics, programming, and domain expertise to extract insights from data.",
            "Exploratory data analysis helps understand data distributions and relationships.",
            "Feature engineering creates meaningful input variables for machine learning models.",
            "Model evaluation uses metrics like accuracy, precision, and recall to assess performance.",
            "Data visualization helps communicate findings and patterns to stakeholders."
        ],
        "artificial_intelligence": [
            "Artificial intelligence aims to create systems that can perform tasks requiring human intelligence.",
            "Expert systems use knowledge bases and inference engines to solve domain-specific problems.",
            "Neural networks are inspired by biological neurons and can learn complex patterns.",
            "Genetic algorithms use evolutionary principles to optimize solutions to problems.",
            "AI ethics addresses concerns about fairness, transparency, and accountability in AI systems."
        ]
    }
    
    sentences = templates.get(topic, templates["machine_learning"])
    num_sentences = random.randint(5, 15)
    selected = random.choices(sentences, k=num_sentences)
    
    # Add some variation
    variations = [
        "This technology has revolutionized many industries.",
        "Researchers continue to develop new techniques and improvements.",
        "The field is rapidly evolving with new breakthroughs.",
        "Applications span across healthcare, finance, and technology sectors.",
        "Understanding these concepts is essential for modern data professionals."
    ]
    
    selected.extend(random.choices(variations, k=random.randint(2, 4)))
    random.shuffle(selected)
    
    return " ".join(selected)

def generate_large_dataset(num_documents: int = 150000, output_dir: Path = Path("./data")):
    """Generate a large dataset for testing"""
    output_dir.mkdir(exist_ok=True, parents=True)
    
    topics = [
        "machine_learning",
        "natural_language_processing",
        "computer_vision",
        "data_science",
        "artificial_intelligence"
    ]
    
    print(f"Generating {num_documents} documents...")
    
    # Generate documents in batches to save memory
    batch_size = 1000
    file_counter = 0
    
    for batch_start in tqdm(range(0, num_documents, batch_size), desc="Generating batches"):
        batch_end = min(batch_start + batch_size, num_documents)
        batch_docs = []
        
        for doc_id in range(batch_start, batch_end):
            topic = random.choice(topics)
            content = generate_document(topic, doc_id)
            
            doc = {
                "id": f"doc_{doc_id:06d}",
                "text": content,
                "topic": topic,
                "doc_id": doc_id
            }
            batch_docs.append(doc)
        
        # Save batch to file
        batch_file = output_dir / f"batch_{file_counter:04d}.jsonl"
        with open(batch_file, 'w') as f:
            for doc in batch_docs:
                f.write(json.dumps(doc) + '\n')
        
        file_counter += 1
    
    print(f"\nGenerated {num_documents} documents in {file_counter} batch files")
    print(f"Output directory: {output_dir}")
    
    # Create a summary file
    summary = {
        "total_documents": num_documents,
        "num_batches": file_counter,
        "topics": topics,
        "output_directory": str(output_dir)
    }
    
    with open(output_dir / "summary.json", 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f"Summary saved to {output_dir / 'summary.json'}")

def generate_small_dataset(num_documents: int = 100, output_dir: Path = Path("./data")):
    """Generate a small dataset for quick testing"""
    output_dir.mkdir(exist_ok=True, parents=True)
    
    topics = [
        "machine_learning",
        "natural_language_processing",
        "computer_vision",
        "data_science",
        "artificial_intelligence"
    ]
    
    print(f"Generating {num_documents} documents...")
    
    for doc_id in tqdm(range(num_documents), desc="Generating documents"):
        topic = random.choice(topics)
        content = generate_document(topic, doc_id)
        
        # Save as individual text file
        filename = f"doc_{doc_id:06d}.txt"
        filepath = output_dir / filename
        
        with open(filepath, 'w') as f:
            f.write(content)
    
    print(f"\nGenerated {num_documents} documents in {output_dir}")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate test data for RAG system")
    parser.add_argument("--num-docs", type=int, default=150000, help="Number of documents to generate")
    parser.add_argument("--output", type=str, default="./data", help="Output directory")
    parser.add_argument("--small", action="store_true", help="Generate small dataset (100 docs) for quick testing")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    
    if args.small:
        generate_small_dataset(num_documents=100, output_dir=output_dir)
    else:
        generate_large_dataset(num_documents=args.num_docs, output_dir=output_dir)
    
    print("\nDone! You can now build the index with:")
    print(f"  python index_builder.py --input {output_dir} --pattern '*.txt'")

