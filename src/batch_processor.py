"""
Batch processing system for efficient embedding insertion with error handling and progress tracking
"""
import logging
import time
import json
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass
from tqdm import tqdm
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
from src.data_loader import SAP_iFlow_Chunk
from src.embeddings import EmbeddingGenerator
from src.database import SupabaseManager

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class BatchProcessingResult:
    """Result of batch processing operation"""
    total_chunks: int
    successful_chunks: int
    failed_chunks: int
    processing_time: float
    errors: List[Dict[str, Any]]
    model_benchmarks: Dict[str, Any]

class BatchProcessor:
    """Handles batch processing of SAP iFlow chunks for embedding generation and storage"""
    
    def __init__(self, embedding_generator: EmbeddingGenerator, database_manager: SupabaseManager):
        self.embedding_generator = embedding_generator
        self.database_manager = database_manager
        self.batch_size = 50  # Default batch size for embedding generation
        self.db_batch_size = 100  # Default batch size for database insertion
        
    def process_chunks_to_embeddings(self, 
                                   chunks: List[SAP_iFlow_Chunk], 
                                   model_keys: List[str],
                                   batch_size: Optional[int] = None,
                                   progress_callback: Optional[Callable] = None) -> BatchProcessingResult:
        """Process chunks to generate embeddings and store in database"""
        
        if batch_size:
            self.batch_size = batch_size
            
        start_time = time.time()
        total_chunks = len(chunks)
        successful_chunks = 0
        failed_chunks = 0
        errors = []
        all_benchmarks = {}
        
        logger.info(f"Starting batch processing of {total_chunks} chunks with models: {model_keys}")
        
        try:
            # Process each model
            for model_key in model_keys:
                logger.info(f"Processing with model: {model_key}")
                
                # Get model dimensions for table creation
                if model_key in self.embedding_generator.models:
                    model_dimensions = self.embedding_generator.models[model_key].dimensions
                    
                    # Ensure table exists with correct dimensions
                    if not self.database_manager.table_exists():
                        self.database_manager.create_embeddings_table(model_dimensions)
                
                # Process chunks in batches
                model_successful = 0
                model_failed = 0
                
                for i in tqdm(range(0, total_chunks, self.batch_size), 
                            desc=f"Processing {model_key}", 
                            unit="batch"):
                    
                    batch_chunks = chunks[i:i + self.batch_size]
                    
                    try:
                        # Generate embeddings for batch
                        batch_texts = [chunk.chunk_text for chunk in batch_chunks]
                        embeddings, benchmark = self.embedding_generator.generate_embeddings(
                            batch_texts, model_key
                        )
                        
                        # Prepare data for database insertion
                        batch_data = []
                        for j, chunk in enumerate(batch_chunks):
                            chunk_data = {
                                'chunk_id': f"{chunk.chunk_id}_{model_key}",
                                'chunk_text': chunk.chunk_text,
                                'instruction': chunk.instruction,
                                'input_text': chunk.input_text,
                                'output': chunk.output,
                                'component_type': chunk.component_type,
                                'file_source': chunk.file_source,
                                'metadata': chunk.metadata,
                                'embedding': embeddings[j],
                                'model_name': model_key
                            }
                            batch_data.append(chunk_data)
                        
                        # Insert into database
                        inserted_count = self.database_manager.insert_embeddings_batch(
                            batch_data, self.db_batch_size
                        )
                        
                        model_successful += len(batch_chunks)
                        
                        # Update progress
                        if progress_callback:
                            progress_callback(i + len(batch_chunks), total_chunks, model_key)
                            
                    except Exception as e:
                        error_info = {
                            'model_key': model_key,
                            'batch_start': i,
                            'batch_size': len(batch_chunks),
                            'error': str(e),
                            'timestamp': time.time()
                        }
                        errors.append(error_info)
                        model_failed += len(batch_chunks)
                        logger.error(f"Error processing batch {i//self.batch_size + 1} for {model_key}: {e}")
                
                # Store model benchmark
                if model_key in self.embedding_generator.benchmarks:
                    all_benchmarks[model_key] = self.embedding_generator.benchmarks[model_key]
                
                logger.info(f"Model {model_key}: {model_successful} successful, {model_failed} failed")
                successful_chunks += model_successful
                failed_chunks += model_failed
        
        except Exception as e:
            logger.error(f"Critical error in batch processing: {e}")
            errors.append({
                'error': f"Critical error: {str(e)}",
                'timestamp': time.time()
            })
        
        processing_time = time.time() - start_time
        
        result = BatchProcessingResult(
            total_chunks=total_chunks * len(model_keys),  # Total across all models
            successful_chunks=successful_chunks,
            failed_chunks=failed_chunks,
            processing_time=processing_time,
            errors=errors,
            model_benchmarks=all_benchmarks
        )
        
        logger.info(f"Batch processing completed in {processing_time:.2f}s")
        logger.info(f"Success rate: {successful_chunks}/{total_chunks * len(model_keys)} ({successful_chunks/(total_chunks * len(model_keys))*100:.1f}%)")
        
        return result
    
    def process_single_model(self, 
                           chunks: List[SAP_iFlow_Chunk], 
                           model_key: str,
                           overwrite_existing: bool = False) -> BatchProcessingResult:
        """Process chunks with a single model"""
        return self.process_chunks_to_embeddings(chunks, [model_key])
    
    def retry_failed_chunks(self, 
                          original_result: BatchProcessingResult, 
                          chunks: List[SAP_iFlow_Chunk],
                          model_keys: List[str],
                          max_retries: int = 3) -> BatchProcessingResult:
        """Retry processing failed chunks"""
        
        if not original_result.errors:
            logger.info("No failed chunks to retry")
            return original_result
        
        logger.info(f"Retrying {len(original_result.errors)} failed batches")
        
        # Extract failed chunk indices from errors
        failed_indices = set()
        for error in original_result.errors:
            batch_start = error.get('batch_start', 0)
            batch_size = error.get('batch_size', self.batch_size)
            for i in range(batch_start, min(batch_start + batch_size, len(chunks))):
                failed_indices.add(i)
        
        failed_chunks = [chunks[i] for i in sorted(failed_indices)]
        
        if not failed_chunks:
            logger.info("No specific failed chunks identified")
            return original_result
        
        # Retry with smaller batch size
        original_batch_size = self.batch_size
        self.batch_size = max(1, self.batch_size // 2)
        
        try:
            retry_result = self.process_chunks_to_embeddings(failed_chunks, model_keys)
            
            # Combine results
            combined_result = BatchProcessingResult(
                total_chunks=original_result.total_chunks,
                successful_chunks=original_result.successful_chunks + retry_result.successful_chunks,
                failed_chunks=original_result.failed_chunks - retry_result.successful_chunks + retry_result.failed_chunks,
                processing_time=original_result.processing_time + retry_result.processing_time,
                errors=original_result.errors + retry_result.errors,
                model_benchmarks={**original_result.model_benchmarks, **retry_result.model_benchmarks}
            )
            
            return combined_result
            
        finally:
            # Restore original batch size
            self.batch_size = original_batch_size
    
    def validate_embeddings(self, model_key: str, sample_size: int = 10) -> Dict[str, Any]:
        """Validate stored embeddings by checking a sample"""
        try:
            # Get sample embeddings from database
            stats = self.database_manager.get_table_stats()
            
            if stats.get('total_records', 0) == 0:
                return {"status": "no_data", "message": "No embeddings found in database"}
            
            # Search for embeddings with the specified model
            sample_sql = f"""
            SELECT chunk_id, chunk_text, embedding, model_name
            FROM {self.database_manager.table_name}
            WHERE model_name = %s
            LIMIT %s
            """
            
            with self.database_manager.pg_connection.cursor() as cursor:
                cursor.execute(sample_sql, (model_key, sample_size))
                sample_records = cursor.fetchall()
            
            if not sample_records:
                return {"status": "no_model_data", "message": f"No embeddings found for model {model_key}"}
            
            validation_results = {
                "status": "success",
                "model_key": model_key,
                "sample_size": len(sample_records),
                "validations": []
            }
            
            # Validate each sample
            for record in sample_records:
                chunk_id, chunk_text, embedding, model_name = record
                
                validation = {
                    "chunk_id": chunk_id,
                    "text_length": len(chunk_text),
                    "embedding_dimensions": len(embedding) if embedding else 0,
                    "has_embedding": embedding is not None,
                    "embedding_norm": np.linalg.norm(embedding) if embedding else 0
                }
                
                validation_results["validations"].append(validation)
            
            # Calculate summary statistics
            if validation_results["validations"]:
                dimensions = [v["embedding_dimensions"] for v in validation_results["validations"]]
                norms = [v["embedding_norm"] for v in validation_results["validations"]]
                
                validation_results["summary"] = {
                    "avg_dimensions": np.mean(dimensions),
                    "consistent_dimensions": len(set(dimensions)) == 1,
                    "avg_norm": np.mean(norms),
                    "all_have_embeddings": all(v["has_embedding"] for v in validation_results["validations"])
                }
            
            return validation_results
            
        except Exception as e:
            logger.error(f"Error validating embeddings: {e}")
            return {"status": "error", "message": str(e)}
    
    def get_processing_summary(self, result: BatchProcessingResult) -> str:
        """Generate a human-readable summary of processing results"""
        summary_lines = [
            f"=== SAP iFlow Embedding Processing Summary ===",
            f"Total chunks processed: {result.total_chunks}",
            f"Successful: {result.successful_chunks} ({result.successful_chunks/result.total_chunks*100:.1f}%)",
            f"Failed: {result.failed_chunks} ({result.failed_chunks/result.total_chunks*100:.1f}%)",
            f"Processing time: {result.processing_time:.2f} seconds",
            f"Average time per chunk: {result.processing_time/result.total_chunks:.3f} seconds",
            "",
            "=== Model Performance ==="
        ]
        
        for model_key, benchmark in result.model_benchmarks.items():
            summary_lines.extend([
                f"Model: {model_key}",
                f"  - Texts per second: {benchmark.get('texts_per_second', 0):.2f}",
                f"  - Memory used: {benchmark.get('memory_used_mb', 0):.1f} MB",
                f"  - Dimensions: {benchmark.get('dimensions', 0)}",
                ""
            ])
        
        if result.errors:
            summary_lines.extend([
                "=== Errors ===",
                f"Total errors: {len(result.errors)}"
            ])
            for i, error in enumerate(result.errors[:5]):  # Show first 5 errors
                summary_lines.append(f"  {i+1}. {error.get('error', 'Unknown error')}")
            
            if len(result.errors) > 5:
                summary_lines.append(f"  ... and {len(result.errors) - 5} more errors")
        
        return "\n".join(summary_lines)
