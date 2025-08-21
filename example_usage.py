"""
Example usage script for SAP iFlow RAG Pipeline
Demonstrates complete workflow from data loading to querying
"""
import sys
from pathlib import Path
import time

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data_loader import SAP_iFlow_DataLoader
from src.embeddings import EmbeddingGenerator
from src.database import SupabaseManager
from src.batch_processor import BatchProcessor
from src.benchmarking import EmbeddingBenchmark
from src.rag_interface import SAP_iFlow_RAG
from config import config

def example_complete_pipeline():
    """Example: Complete pipeline from data loading to querying"""
    print("=== SAP iFlow RAG Pipeline Example ===\n")
    
    # 1. Initialize components
    print("1. Initializing components...")
    data_loader = SAP_iFlow_DataLoader()
    embedding_generator = EmbeddingGenerator()
    database_manager = SupabaseManager()
    
    # Connect to database
    database_manager.connect()
    database_manager.enable_pgvector()
    
    # Initialize embedding models (start with lightweight models)
    embedding_generator.add_model("mini_lm", 
        embedding_generator.SentenceTransformerModel("sentence-transformers/all-MiniLM-L6-v2"))
    embedding_generator.add_model("mpnet", 
        embedding_generator.SentenceTransformerModel("sentence-transformers/all-mpnet-base-v2"))
    
    print("✓ Components initialized\n")
    
    # 2. Load and analyze data
    print("2. Loading SAP iFlow data...")
    chunks = data_loader.process_all_files()
    
    if not chunks:
        print("❌ No data found. Please ensure your JSON files are in the correct location.")
        return
    
    stats = data_loader.get_statistics()
    print(f"✓ Loaded {stats['total_chunks']} chunks")
    print(f"  Component types: {list(stats['component_types'].keys())}")
    print(f"  Average chunk length: {stats['average_chunk_length']:.0f} characters\n")
    
    # 3. Process embeddings
    print("3. Generating embeddings...")
    batch_processor = BatchProcessor(embedding_generator, database_manager)
    
    # Process with multiple models
    model_keys = ["mini_lm", "mpnet"]
    result = batch_processor.process_chunks_to_embeddings(chunks, model_keys)
    
    print(f"✓ Processing completed:")
    print(f"  Successful: {result.successful_chunks}")
    print(f"  Failed: {result.failed_chunks}")
    print(f"  Processing time: {result.processing_time:.2f}s\n")
    
    # 4. Validate embeddings
    print("4. Validating embeddings...")
    for model_key in model_keys:
        validation = batch_processor.validate_embeddings(model_key, sample_size=5)
        if validation["status"] == "success":
            print(f"✓ {model_key}: {validation['sample_size']} samples validated")
        else:
            print(f"❌ {model_key}: {validation.get('message', 'Validation failed')}")
    print()
    
    # 5. Create RAG interface and test queries
    print("5. Testing RAG queries...")
    rag = SAP_iFlow_RAG(embedding_generator, database_manager)
    
    # Test queries
    test_queries = [
        "How to create a Groovy script for invoice processing?",
        "Configure SOAP adapter for S/4HANA integration",
        "Set up error handling in SAP CPI",
        "Create message mapping for business partner data"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\nQuery {i}: {query}")
        result = rag.query(query, model_key="mini_lm", top_k=3)
        
        print(f"Found {result.total_results} results in {result.processing_time:.3f}s:")
        for j, res in enumerate(result.results, 1):
            print(f"  {j}. [{res['component_type']}] Score: {res['similarity_score']:.3f}")
            print(f"     {res['instruction'][:80]}...")
    
    print("\n✓ RAG pipeline example completed successfully!")
    
    # Cleanup
    database_manager.disconnect()

def example_model_comparison():
    """Example: Compare different embedding models"""
    print("=== Model Comparison Example ===\n")
    
    # Initialize components
    data_loader = SAP_iFlow_DataLoader()
    embedding_generator = EmbeddingGenerator()
    database_manager = SupabaseManager()
    
    database_manager.connect()
    
    # Load data
    chunks = data_loader.process_all_files()
    if not chunks:
        print("No data available for comparison")
        return
    
    # Initialize models
    embedding_generator.initialize_default_models()
    available_models = list(embedding_generator.models.keys())
    print(f"Available models: {available_models}")
    
    # Run benchmarks
    benchmark = EmbeddingBenchmark(embedding_generator, database_manager)
    
    # Use smaller sample for quick comparison
    sample_size = min(20, len(chunks))
    results = benchmark.run_comprehensive_benchmark(chunks, available_models[:3], sample_size)
    
    # Display comparison
    print("\n=== Performance Comparison ===")
    for model_key, model_result in results["model_results"].items():
        if "error" not in model_result:
            perf = model_result["performance"]
            print(f"\n{model_key}:")
            print(f"  Speed: {perf['texts_per_second']:.1f} texts/sec")
            print(f"  Memory: {perf['memory_used_mb']:.1f} MB")
            print(f"  Dimensions: {perf['generation_benchmark']['dimensions']}")
    
    # Display recommendations
    recommendations = results["comparative_analysis"].get("recommendations", {})
    print("\n=== Recommendations ===")
    for key, value in recommendations.items():
        if value:
            print(f"{key.replace('_', ' ').title()}: {value}")
    
    database_manager.disconnect()

def example_component_specific_search():
    """Example: Search within specific component types"""
    print("=== Component-Specific Search Example ===\n")
    
    # Initialize components
    embedding_generator = EmbeddingGenerator()
    database_manager = SupabaseManager()
    
    database_manager.connect()
    embedding_generator.add_model("mini_lm", 
        embedding_generator.SentenceTransformerModel("sentence-transformers/all-MiniLM-L6-v2"))
    
    rag = SAP_iFlow_RAG(embedding_generator, database_manager)
    
    # Check available component types
    component_types = rag.get_available_component_types()
    print("Available component types:")
    for ct in component_types[:5]:  # Show first 5
        print(f"  - {ct['component_type']}: {ct['count']} items")
    
    if not component_types:
        print("No data available. Please run the main pipeline first.")
        return
    
    # Search within specific component types
    print("\n=== Component-Specific Searches ===")
    
    # Example 1: Search for Groovy scripts
    if any(ct['component_type'] == 'groovy_script' for ct in component_types):
        print("\n1. Searching for Groovy scripts:")
        result = rag.semantic_search_by_component(
            component_type="groovy_script",
            query_text="data transformation function",
            top_k=3
        )
        
        for i, res in enumerate(result.results, 1):
            print(f"   {i}. Score: {res['similarity_score']:.3f}")
            print(f"      {res['instruction'][:100]}...")
    
    # Example 2: Search for XML configurations
    if any(ct['component_type'] == 'xml_config' for ct in component_types):
        print("\n2. Searching for XML configurations:")
        result = rag.semantic_search_by_component(
            component_type="xml_config",
            query_text="project configuration",
            top_k=3
        )
        
        for i, res in enumerate(result.results, 1):
            print(f"   {i}. Score: {res['similarity_score']:.3f}")
            print(f"      {res['instruction'][:100]}...")
    
    database_manager.disconnect()

def example_batch_evaluation():
    """Example: Batch evaluation of query performance"""
    print("=== Batch Evaluation Example ===\n")
    
    # Initialize components
    embedding_generator = EmbeddingGenerator()
    database_manager = SupabaseManager()
    
    database_manager.connect()
    embedding_generator.add_model("mini_lm", 
        embedding_generator.SentenceTransformerModel("sentence-transformers/all-MiniLM-L6-v2"))
    
    rag = SAP_iFlow_RAG(embedding_generator, database_manager)
    
    # Define test queries
    test_queries = [
        "Groovy script for invoice processing",
        "SOAP adapter configuration",
        "Error handling setup",
        "Message mapping creation",
        "Certificate authentication",
        "Business partner integration",
        "S/4HANA connection",
        "Data transformation logic",
        "Integration flow design",
        "Property configuration"
    ]
    
    print(f"Evaluating {len(test_queries)} test queries...")
    
    # Run batch evaluation
    evaluation = rag.batch_query_evaluation(test_queries, model_key="mini_lm")
    
    # Display results
    print(f"\n=== Evaluation Results ===")
    print(f"Total queries: {evaluation['total_queries']}")
    print(f"Successful queries: {evaluation['successful_queries']}")
    print(f"Success rate: {evaluation['successful_queries']/evaluation['total_queries']*100:.1f}%")
    print(f"Average processing time: {evaluation['avg_processing_time']:.3f}s")
    
    # Show detailed results for first few queries
    print(f"\n=== Sample Results ===")
    for i, result in enumerate(evaluation['results'][:3], 1):
        if 'error' not in result:
            print(f"{i}. Query: {result['query']}")
            print(f"   Results: {result['num_results']}")
            print(f"   Time: {result['processing_time']:.3f}s")
            print(f"   Avg similarity: {result['avg_similarity']:.3f}")
        else:
            print(f"{i}. Query: {result['query']} - ERROR: {result['error']}")
    
    database_manager.disconnect()

def main():
    """Main function to run examples"""
    print("SAP iFlow RAG Pipeline Examples\n")
    print("Choose an example to run:")
    print("1. Complete pipeline (data loading to querying)")
    print("2. Model comparison and benchmarking")
    print("3. Component-specific search")
    print("4. Batch query evaluation")
    print("5. Run all examples")
    
    try:
        choice = input("\nEnter your choice (1-5): ").strip()
        
        if choice == "1":
            example_complete_pipeline()
        elif choice == "2":
            example_model_comparison()
        elif choice == "3":
            example_component_specific_search()
        elif choice == "4":
            example_batch_evaluation()
        elif choice == "5":
            print("Running all examples...\n")
            example_complete_pipeline()
            print("\n" + "="*50 + "\n")
            example_model_comparison()
            print("\n" + "="*50 + "\n")
            example_component_specific_search()
            print("\n" + "="*50 + "\n")
            example_batch_evaluation()
        else:
            print("Invalid choice. Please run the script again.")
    
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
    except Exception as e:
        print(f"Error running example: {e}")

if __name__ == "__main__":
    main()
