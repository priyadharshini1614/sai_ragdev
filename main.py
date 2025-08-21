"""
Main execution script for SAP iFlow RAG Pipeline
"""
import logging
import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data_loader import SAP_iFlow_DataLoader
from src.embeddings import EmbeddingGenerator
from src.database import SupabaseManager
from src.batch_processor import BatchProcessor
from src.benchmarking import EmbeddingBenchmark
from src.rag_interface import SAP_iFlow_RAG
from config import config

# Set up logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def setup_pipeline():
    """Initialize all pipeline components"""
    logger.info("Setting up SAP iFlow RAG Pipeline...")
    
    # Validate configuration
    config_status = config.validate_config()
    if not config_status["valid"]:
        logger.error(f"Configuration issues: {config_status['issues']}")
        return None, None, None, None, None
    
    # Initialize components
    data_loader = SAP_iFlow_DataLoader()
    embedding_generator = EmbeddingGenerator()
    database_manager = SupabaseManager()
    
    # Connect to database
    database_manager.connect()
    database_manager.enable_pgvector()
    
    # Initialize embedding models
    embedding_generator.initialize_default_models()
    
    # Initialize other components
    batch_processor = BatchProcessor(embedding_generator, database_manager)
    rag_interface = SAP_iFlow_RAG(embedding_generator, database_manager)
    
    logger.info("Pipeline setup completed successfully")
    return data_loader, embedding_generator, database_manager, batch_processor, rag_interface

def load_and_process_data(data_loader, batch_processor, model_keys=None):
    """Load data and process embeddings"""
    logger.info("Loading SAP iFlow data...")
    
    # Load all available data
    chunks = data_loader.process_all_files()
    
    if not chunks:
        logger.error("No data loaded. Please check your data files.")
        return None
    
    # Print data statistics
    stats = data_loader.get_statistics()
    logger.info(f"Data Statistics: {stats}")
    
    # Default models to process
    if model_keys is None:
        model_keys = ["mini_lm", "mpnet", "codebert"]
    
    # Filter available models
    available_models = list(batch_processor.embedding_generator.models.keys())
    model_keys = [m for m in model_keys if m in available_models]
    
    if not model_keys:
        logger.error("No valid models available for processing")
        return None
    
    logger.info(f"Processing with models: {model_keys}")
    
    # Process embeddings
    result = batch_processor.process_chunks_to_embeddings(chunks, model_keys)
    
    # Print summary
    summary = batch_processor.get_processing_summary(result)
    print(summary)
    
    return result

def run_benchmarks(chunks, embedding_generator, database_manager):
    """Run comprehensive benchmarks"""
    logger.info("Running embedding benchmarks...")
    
    benchmark = EmbeddingBenchmark(embedding_generator, database_manager)
    
    # Use sample for benchmarking to save time
    sample_size = min(50, len(chunks))
    
    available_models = list(embedding_generator.models.keys())
    results = benchmark.run_comprehensive_benchmark(chunks, available_models, sample_size)
    
    # Export results
    benchmark.export_benchmark_report("benchmark_results.json")
    
    # Print summary
    print("\n=== Benchmark Summary ===")
    comparative = results.get("comparative_analysis", {})
    recommendations = comparative.get("recommendations", {})
    
    for key, value in recommendations.items():
        if value:
            print(f"{key.replace('_', ' ').title()}: {value}")
    
    return results

def interactive_demo(rag_interface):
    """Run interactive demo"""
    print("\n=== SAP iFlow RAG Demo ===")
    
    # Check if we have data
    stats = rag_interface.database_manager.get_table_stats()
    if stats.get("total_records", 0) == 0:
        print("No embeddings found in database. Please run data processing first.")
        return
    
    print(f"Database contains {stats.get('total_records', 0)} embeddings")
    
    # Sample queries
    sample_queries = [
        "How to create a Groovy script for invoice processing?",
        "Configure SOAP adapter for S/4HANA integration",
        "Set up error handling in SAP CPI",
        "Create message mapping for business partner data",
        "Configure certificate authentication"
    ]
    
    print("\nSample queries you can try:")
    for i, query in enumerate(sample_queries, 1):
        print(f"{i}. {query}")
    
    print("\nTry a sample query:")
    result = rag_interface.query(sample_queries[0], top_k=3)
    
    print(f"\nQuery: {result.query}")
    print(f"Found {result.total_results} results in {result.processing_time:.3f}s:")
    
    for i, res in enumerate(result.results, 1):
        print(f"\n{i}. [{res['component_type']}] Similarity: {res['similarity_score']:.3f}")
        print(f"   Instruction: {res['instruction'][:150]}...")
        print(f"   Content: {res['chunk_text'][:200]}...")
    
    # Start interactive session
    print("\nStarting interactive session...")
    rag_interface.interactive_query_session()

def main():
    """Main execution function"""
    parser = argparse.ArgumentParser(description="SAP iFlow RAG Pipeline")
    parser.add_argument("--mode", choices=["setup", "process", "benchmark", "demo", "all"], 
                       default="all", help="Execution mode")
    parser.add_argument("--models", nargs="+", default=["mini_lm", "mpnet"], 
                       help="Embedding models to use")
    parser.add_argument("--skip-processing", action="store_true", 
                       help="Skip data processing (use existing embeddings)")
    
    args = parser.parse_args()
    
    try:
        # Setup pipeline
        components = setup_pipeline()
        if not all(components):
            logger.error("Failed to setup pipeline")
            return
        
        data_loader, embedding_generator, database_manager, batch_processor, rag_interface = components
        
        if args.mode in ["setup"]:
            print("Pipeline setup completed successfully!")
            return
        
        # Load data
        chunks = data_loader.process_all_files()
        if not chunks:
            logger.error("No data available")
            return
        
        # Process embeddings
        if args.mode in ["process", "all"] and not args.skip_processing:
            result = load_and_process_data(data_loader, batch_processor, args.models)
            if not result:
                logger.error("Data processing failed")
                return
        
        # Run benchmarks
        if args.mode in ["benchmark", "all"]:
            benchmark_results = run_benchmarks(chunks, embedding_generator, database_manager)
        
        # Run demo
        if args.mode in ["demo", "all"]:
            interactive_demo(rag_interface)
        
    except KeyboardInterrupt:
        print("\nOperation cancelled by user")
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        raise
    finally:
        # Cleanup
        if 'database_manager' in locals():
            database_manager.disconnect()

if __name__ == "__main__":
    main()
