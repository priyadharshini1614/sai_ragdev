"""
RAG Query Interface for SAP iFlow knowledge retrieval
"""
import logging
import time
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from dataclasses import dataclass
from src.embeddings import EmbeddingGenerator
from src.database import SupabaseManager

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class RAGResult:
    """Result from RAG query"""
    query: str
    results: List[Dict[str, Any]]
    processing_time: float
    model_used: str
    total_results: int
    similarity_threshold: float

class SAP_iFlow_RAG:
    """RAG interface for SAP iFlow knowledge retrieval"""
    
    def __init__(self, embedding_generator: EmbeddingGenerator, database_manager: SupabaseManager):
        self.embedding_generator = embedding_generator
        self.database_manager = database_manager
        self.default_model = "mini_lm"  # Default embedding model
        
    def query(self, 
              query_text: str, 
              model_key: Optional[str] = None,
              top_k: int = 5,
              similarity_threshold: float = 0.7,
              component_type_filter: Optional[str] = None,
              include_metadata: bool = True) -> RAGResult:
        """
        Perform RAG query to retrieve relevant SAP iFlow knowledge
        
        Args:
            query_text: The query text
            model_key: Embedding model to use (defaults to self.default_model)
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score
            component_type_filter: Filter by component type
            include_metadata: Whether to include metadata in results
        """
        
        if not model_key:
            model_key = self.default_model
            
        if model_key not in self.embedding_generator.models:
            raise ValueError(f"Model {model_key} not available. Available models: {list(self.embedding_generator.models.keys())}")
        
        start_time = time.time()
        
        try:
            # Generate query embedding
            query_embedding, _ = self.embedding_generator.generate_embeddings([query_text], model_key)
            query_vector = query_embedding[0]
            
            # Search for similar embeddings
            search_results = self.database_manager.search_similar_embeddings(
                query_embedding=query_vector,
                limit=top_k,
                similarity_threshold=similarity_threshold,
                component_type=component_type_filter,
                model_name=model_key
            )
            
            processing_time = time.time() - start_time
            
            # Format results
            formatted_results = []
            for result in search_results:
                formatted_result = {
                    "chunk_id": result["chunk_id"],
                    "similarity_score": result["similarity_score"],
                    "component_type": result["component_type"],
                    "instruction": result["instruction"],
                    "chunk_text": result["chunk_text"][:500] + "..." if len(result["chunk_text"]) > 500 else result["chunk_text"]
                }
                
                if include_metadata:
                    formatted_result["metadata"] = result.get("metadata", {})
                    formatted_result["input_text"] = result.get("input_text", "")
                    formatted_result["output"] = result.get("output", "")[:200] + "..." if len(result.get("output", "")) > 200 else result.get("output", "")
                
                formatted_results.append(formatted_result)
            
            rag_result = RAGResult(
                query=query_text,
                results=formatted_results,
                processing_time=processing_time,
                model_used=model_key,
                total_results=len(formatted_results),
                similarity_threshold=similarity_threshold
            )
            
            logger.info(f"RAG query completed: {len(formatted_results)} results in {processing_time:.3f}s")
            return rag_result
            
        except Exception as e:
            logger.error(f"Error in RAG query: {e}")
            raise
    
    def multi_model_query(self, 
                         query_text: str,
                         model_keys: List[str],
                         top_k: int = 5,
                         similarity_threshold: float = 0.7) -> Dict[str, RAGResult]:
        """Query using multiple embedding models and compare results"""
        
        results = {}
        
        for model_key in model_keys:
            if model_key in self.embedding_generator.models:
                try:
                    result = self.query(
                        query_text=query_text,
                        model_key=model_key,
                        top_k=top_k,
                        similarity_threshold=similarity_threshold
                    )
                    results[model_key] = result
                except Exception as e:
                    logger.error(f"Error querying with model {model_key}: {e}")
                    results[model_key] = None
        
        return results
    
    def semantic_search_by_component(self, 
                                   component_type: str,
                                   query_text: str,
                                   model_key: Optional[str] = None,
                                   top_k: int = 10) -> RAGResult:
        """Search within a specific component type"""
        
        return self.query(
            query_text=query_text,
            model_key=model_key,
            top_k=top_k,
            component_type_filter=component_type,
            similarity_threshold=0.5  # Lower threshold for component-specific search
        )
    
    def find_similar_implementations(self, 
                                   reference_chunk_id: str,
                                   model_key: Optional[str] = None,
                                   top_k: int = 5) -> RAGResult:
        """Find similar implementations to a reference chunk"""
        
        if not model_key:
            model_key = self.default_model
        
        try:
            # Get the reference chunk
            get_chunk_sql = f"""
            SELECT chunk_text, component_type, embedding
            FROM {self.database_manager.table_name}
            WHERE chunk_id = %s AND model_name = %s
            """
            
            with self.database_manager.pg_connection.cursor() as cursor:
                cursor.execute(get_chunk_sql, (reference_chunk_id, model_key))
                result = cursor.fetchone()
            
            if not result:
                raise ValueError(f"Reference chunk {reference_chunk_id} not found for model {model_key}")
            
            chunk_text, component_type, embedding = result
            
            # Search for similar chunks
            search_results = self.database_manager.search_similar_embeddings(
                query_embedding=np.array(embedding),
                limit=top_k + 1,  # +1 to exclude the reference itself
                similarity_threshold=0.6,
                component_type=component_type,
                model_name=model_key
            )
            
            # Filter out the reference chunk
            filtered_results = [r for r in search_results if r["chunk_id"] != reference_chunk_id][:top_k]
            
            rag_result = RAGResult(
                query=f"Similar to: {chunk_text[:100]}...",
                results=filtered_results,
                processing_time=0.0,  # No embedding generation needed
                model_used=model_key,
                total_results=len(filtered_results),
                similarity_threshold=0.6
            )
            
            return rag_result
            
        except Exception as e:
            logger.error(f"Error finding similar implementations: {e}")
            raise
    
    def get_component_type_examples(self, 
                                  component_type: str,
                                  limit: int = 5) -> List[Dict[str, Any]]:
        """Get examples of a specific component type"""
        
        try:
            examples_sql = f"""
            SELECT chunk_id, instruction, chunk_text, metadata
            FROM {self.database_manager.table_name}
            WHERE component_type = %s
            ORDER BY created_at DESC
            LIMIT %s
            """
            
            with self.database_manager.pg_connection.cursor() as cursor:
                cursor.execute(examples_sql, (component_type, limit))
                results = cursor.fetchall()
            
            examples = []
            for result in results:
                chunk_id, instruction, chunk_text, metadata = result
                examples.append({
                    "chunk_id": chunk_id,
                    "instruction": instruction,
                    "chunk_text": chunk_text[:300] + "..." if len(chunk_text) > 300 else chunk_text,
                    "metadata": metadata
                })
            
            return examples
            
        except Exception as e:
            logger.error(f"Error getting component type examples: {e}")
            return []
    
    def get_available_component_types(self) -> List[Dict[str, Any]]:
        """Get list of available component types with counts"""
        
        try:
            stats = self.database_manager.get_table_stats()
            return stats.get("component_distribution", [])
        except Exception as e:
            logger.error(f"Error getting component types: {e}")
            return []
    
    def explain_result(self, result: Dict[str, Any], query_text: str) -> str:
        """Generate explanation for why a result was retrieved"""
        
        explanation_parts = [
            f"This result was retrieved with a similarity score of {result['similarity_score']:.3f}.",
            f"Component type: {result['component_type']}",
        ]
        
        # Analyze metadata for additional context
        metadata = result.get("metadata", {})
        if metadata:
            if metadata.get("has_code"):
                explanation_parts.append("Contains code/script content.")
            if metadata.get("has_xml"):
                explanation_parts.append("Contains XML configuration.")
            if metadata.get("sap_systems"):
                systems = ", ".join(metadata["sap_systems"])
                explanation_parts.append(f"Related to SAP systems: {systems}")
            if metadata.get("technologies"):
                techs = ", ".join(metadata["technologies"])
                explanation_parts.append(f"Uses technologies: {techs}")
        
        # Simple keyword matching explanation
        query_words = set(query_text.lower().split())
        result_words = set(result["chunk_text"].lower().split())
        common_words = query_words.intersection(result_words)
        
        if common_words:
            explanation_parts.append(f"Shares keywords: {', '.join(list(common_words)[:5])}")
        
        return " ".join(explanation_parts)
    
    def interactive_query_session(self):
        """Start an interactive query session"""
        
        print("=== SAP iFlow RAG Interactive Query Session ===")
        print("Available models:", list(self.embedding_generator.models.keys()))
        print("Available component types:", [ct["component_type"] for ct in self.get_available_component_types()[:10]])
        print("\nCommands:")
        print("  query <text> - Search for relevant SAP iFlow content")
        print("  model <model_key> - Change embedding model")
        print("  filter <component_type> - Set component type filter")
        print("  examples <component_type> - Show examples of component type")
        print("  stats - Show database statistics")
        print("  quit - Exit session")
        print()
        
        current_model = self.default_model
        current_filter = None
        
        while True:
            try:
                user_input = input(f"[{current_model}] RAG> ").strip()
                
                if not user_input:
                    continue
                
                if user_input.lower() == "quit":
                    break
                
                parts = user_input.split(" ", 1)
                command = parts[0].lower()
                
                if command == "query" and len(parts) > 1:
                    query_text = parts[1]
                    result = self.query(
                        query_text=query_text,
                        model_key=current_model,
                        component_type_filter=current_filter,
                        top_k=3
                    )
                    
                    print(f"\nFound {result.total_results} results in {result.processing_time:.3f}s:")
                    for i, res in enumerate(result.results, 1):
                        print(f"\n{i}. [{res['component_type']}] Score: {res['similarity_score']:.3f}")
                        print(f"   Instruction: {res['instruction'][:100]}...")
                        print(f"   Content: {res['chunk_text'][:150]}...")
                
                elif command == "model" and len(parts) > 1:
                    model_key = parts[1]
                    if model_key in self.embedding_generator.models:
                        current_model = model_key
                        print(f"Switched to model: {model_key}")
                    else:
                        print(f"Model {model_key} not available")
                
                elif command == "filter" and len(parts) > 1:
                    current_filter = parts[1]
                    print(f"Component type filter set to: {current_filter}")
                
                elif command == "filter" and len(parts) == 1:
                    current_filter = None
                    print("Component type filter cleared")
                
                elif command == "examples" and len(parts) > 1:
                    component_type = parts[1]
                    examples = self.get_component_type_examples(component_type, 3)
                    print(f"\nExamples of {component_type}:")
                    for i, ex in enumerate(examples, 1):
                        print(f"{i}. {ex['instruction'][:100]}...")
                
                elif command == "stats":
                    stats = self.database_manager.get_table_stats()
                    print(f"\nDatabase Statistics:")
                    print(f"Total records: {stats.get('total_records', 0)}")
                    print(f"Component types: {stats.get('unique_component_types', 0)}")
                    print(f"Models: {stats.get('unique_models', 0)}")
                
                else:
                    print("Unknown command. Type 'quit' to exit.")
                    
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")
        
        print("\nGoodbye!")
    
    def batch_query_evaluation(self, 
                             test_queries: List[str],
                             model_key: Optional[str] = None) -> Dict[str, Any]:
        """Evaluate RAG performance on a batch of test queries"""
        
        if not model_key:
            model_key = self.default_model
        
        results = []
        total_time = 0
        
        for query in test_queries:
            try:
                result = self.query(query, model_key=model_key, top_k=5)
                results.append({
                    "query": query,
                    "num_results": result.total_results,
                    "processing_time": result.processing_time,
                    "avg_similarity": np.mean([r["similarity_score"] for r in result.results]) if result.results else 0
                })
                total_time += result.processing_time
            except Exception as e:
                results.append({
                    "query": query,
                    "error": str(e)
                })
        
        evaluation = {
            "total_queries": len(test_queries),
            "successful_queries": len([r for r in results if "error" not in r]),
            "total_processing_time": total_time,
            "avg_processing_time": total_time / len(test_queries),
            "results": results
        }
        
        return evaluation
