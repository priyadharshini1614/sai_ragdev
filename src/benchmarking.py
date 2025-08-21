"""
Performance benchmarking and evaluation system for SAP iFlow embedding models
"""
import time
import logging
import json
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
from src.data_loader import SAP_iFlow_Chunk
from src.embeddings import EmbeddingGenerator
from src.database import SupabaseManager

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingBenchmark:
    """Comprehensive benchmarking system for embedding models"""
    
    def __init__(self, embedding_generator: EmbeddingGenerator, database_manager: SupabaseManager):
        self.embedding_generator = embedding_generator
        self.database_manager = database_manager
        self.benchmark_results = {}
        
    def run_comprehensive_benchmark(self, 
                                  chunks: List[SAP_iFlow_Chunk], 
                                  model_keys: List[str],
                                  sample_size: Optional[int] = None) -> Dict[str, Any]:
        """Run comprehensive benchmark across multiple models"""
        
        if sample_size and sample_size < len(chunks):
            # Use stratified sampling to maintain component type distribution
            chunks = self._stratified_sample(chunks, sample_size)
        
        logger.info(f"Running comprehensive benchmark on {len(chunks)} chunks with {len(model_keys)} models")
        
        results = {
            "benchmark_info": {
                "total_chunks": len(chunks),
                "models_tested": model_keys,
                "timestamp": time.time()
            },
            "model_results": {},
            "comparative_analysis": {}
        }
        
        # Test each model
        for model_key in model_keys:
            logger.info(f"Benchmarking model: {model_key}")
            model_result = self._benchmark_single_model(chunks, model_key)
            results["model_results"][model_key] = model_result
        
        # Comparative analysis
        results["comparative_analysis"] = self._comparative_analysis(results["model_results"])
        
        self.benchmark_results = results
        return results
    
    def _benchmark_single_model(self, chunks: List[SAP_iFlow_Chunk], model_key: str) -> Dict[str, Any]:
        """Benchmark a single embedding model"""
        
        texts = [chunk.chunk_text for chunk in chunks]
        
        # Performance metrics
        start_time = time.time()
        start_memory = self._get_memory_usage()
        
        try:
            embeddings, generation_benchmark = self.embedding_generator.generate_embeddings(texts, model_key)
            
            end_time = time.time()
            end_memory = self._get_memory_usage()
            
            # Quality metrics
            quality_metrics = self._evaluate_embedding_quality(embeddings, chunks)
            
            # Retrieval performance
            retrieval_metrics = self._evaluate_retrieval_performance(embeddings, chunks, model_key)
            
            # Clustering analysis
            clustering_metrics = self._evaluate_clustering_performance(embeddings, chunks)
            
            result = {
                "performance": {
                    "total_time": end_time - start_time,
                    "texts_per_second": len(texts) / (end_time - start_time),
                    "memory_used_mb": end_memory - start_memory,
                    "generation_benchmark": generation_benchmark
                },
                "quality": quality_metrics,
                "retrieval": retrieval_metrics,
                "clustering": clustering_metrics,
                "model_info": self.embedding_generator.models[model_key].get_model_info()
            }
            
            return result
            
        except Exception as e:
            logger.error(f"Error benchmarking model {model_key}: {e}")
            return {"error": str(e)}
    
    def _evaluate_embedding_quality(self, embeddings: np.ndarray, chunks: List[SAP_iFlow_Chunk]) -> Dict[str, Any]:
        """Evaluate the quality of embeddings"""
        
        # Basic statistics
        norms = np.linalg.norm(embeddings, axis=1)
        
        # Similarity analysis by component type
        component_similarities = {}
        component_types = list(set(chunk.component_type for chunk in chunks))
        
        for comp_type in component_types:
            type_indices = [i for i, chunk in enumerate(chunks) if chunk.component_type == comp_type]
            if len(type_indices) > 1:
                type_embeddings = embeddings[type_indices]
                similarity_matrix = cosine_similarity(type_embeddings)
                # Average similarity within component type (excluding diagonal)
                mask = ~np.eye(similarity_matrix.shape[0], dtype=bool)
                avg_similarity = similarity_matrix[mask].mean()
                component_similarities[comp_type] = avg_similarity
        
        # Diversity metrics
        overall_similarity = cosine_similarity(embeddings)
        mask = ~np.eye(overall_similarity.shape[0], dtype=bool)
        avg_overall_similarity = overall_similarity[mask].mean()
        
        return {
            "embedding_stats": {
                "mean_norm": float(norms.mean()),
                "std_norm": float(norms.std()),
                "min_norm": float(norms.min()),
                "max_norm": float(norms.max())
            },
            "similarity_analysis": {
                "avg_overall_similarity": float(avg_overall_similarity),
                "component_type_similarities": component_similarities,
                "similarity_std": float(overall_similarity[mask].std())
            },
            "diversity_score": 1 - avg_overall_similarity  # Higher is more diverse
        }
    
    def _evaluate_retrieval_performance(self, embeddings: np.ndarray, chunks: List[SAP_iFlow_Chunk], model_key: str) -> Dict[str, Any]:
        """Evaluate retrieval performance using synthetic queries"""
        
        # Create test queries from different component types
        test_queries = []
        query_labels = []
        
        component_types = list(set(chunk.component_type for chunk in chunks))
        
        for comp_type in component_types:
            type_chunks = [chunk for chunk in chunks if chunk.component_type == comp_type]
            if len(type_chunks) >= 3:  # Need at least 3 for meaningful test
                # Use one as query, others as relevant documents
                query_chunk = type_chunks[0]
                test_queries.append(query_chunk.chunk_text)
                query_labels.append(comp_type)
        
        if not test_queries:
            return {"error": "Not enough data for retrieval evaluation"}
        
        # Generate query embeddings
        query_embeddings, _ = self.embedding_generator.generate_embeddings(test_queries, model_key)
        
        # Evaluate retrieval for each query
        retrieval_scores = []
        
        for i, (query_emb, expected_type) in enumerate(zip(query_embeddings, query_labels)):
            # Calculate similarities
            similarities = cosine_similarity([query_emb], embeddings)[0]
            
            # Get top-k results
            top_k = min(10, len(embeddings))
            top_indices = np.argsort(similarities)[::-1][:top_k]
            
            # Calculate precision at k
            relevant_count = sum(1 for idx in top_indices if chunks[idx].component_type == expected_type)
            precision_at_k = relevant_count / top_k
            
            # Calculate MRR (Mean Reciprocal Rank)
            first_relevant_rank = None
            for rank, idx in enumerate(top_indices, 1):
                if chunks[idx].component_type == expected_type:
                    first_relevant_rank = rank
                    break
            
            mrr = 1.0 / first_relevant_rank if first_relevant_rank else 0.0
            
            retrieval_scores.append({
                "precision_at_10": precision_at_k,
                "mrr": mrr,
                "query_type": expected_type
            })
        
        # Aggregate metrics
        avg_precision = np.mean([score["precision_at_10"] for score in retrieval_scores])
        avg_mrr = np.mean([score["mrr"] for score in retrieval_scores])
        
        return {
            "avg_precision_at_10": float(avg_precision),
            "avg_mrr": float(avg_mrr),
            "per_query_results": retrieval_scores,
            "num_test_queries": len(test_queries)
        }
    
    def _evaluate_clustering_performance(self, embeddings: np.ndarray, chunks: List[SAP_iFlow_Chunk]) -> Dict[str, Any]:
        """Evaluate how well embeddings cluster by component type"""
        
        try:
            # Get true labels
            component_types = [chunk.component_type for chunk in chunks]
            unique_types = list(set(component_types))
            
            if len(unique_types) < 2:
                return {"error": "Need at least 2 component types for clustering evaluation"}
            
            # Perform K-means clustering
            n_clusters = min(len(unique_types), 10)  # Limit clusters for performance
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(embeddings)
            
            # Calculate silhouette score
            from sklearn.metrics import silhouette_score, adjusted_rand_score
            silhouette_avg = silhouette_score(embeddings, cluster_labels)
            
            # Calculate ARI with true component types
            # Map component types to numeric labels
            type_to_label = {comp_type: i for i, comp_type in enumerate(unique_types)}
            true_labels = [type_to_label[comp_type] for comp_type in component_types]
            
            ari_score = adjusted_rand_score(true_labels, cluster_labels)
            
            return {
                "silhouette_score": float(silhouette_avg),
                "adjusted_rand_index": float(ari_score),
                "n_clusters": n_clusters,
                "n_component_types": len(unique_types)
            }
            
        except Exception as e:
            logger.error(f"Error in clustering evaluation: {e}")
            return {"error": str(e)}
    
    def _comparative_analysis(self, model_results: Dict[str, Any]) -> Dict[str, Any]:
        """Perform comparative analysis across models"""
        
        successful_models = {k: v for k, v in model_results.items() if "error" not in v}
        
        if len(successful_models) < 2:
            return {"message": "Need at least 2 successful models for comparison"}
        
        # Performance comparison
        performance_comparison = {}
        for metric in ["texts_per_second", "memory_used_mb"]:
            values = {}
            for model_key, result in successful_models.items():
                if metric in result.get("performance", {}):
                    values[model_key] = result["performance"][metric]
            
            if values:
                best_model = max(values.keys(), key=lambda k: values[k]) if metric == "texts_per_second" else min(values.keys(), key=lambda k: values[k])
                performance_comparison[metric] = {
                    "values": values,
                    "best_model": best_model
                }
        
        # Quality comparison
        quality_comparison = {}
        for metric in ["diversity_score", "avg_overall_similarity"]:
            values = {}
            for model_key, result in successful_models.items():
                if metric in result.get("quality", {}):
                    values[model_key] = result["quality"][metric]
            
            if values:
                best_model = max(values.keys(), key=lambda k: values[k])
                quality_comparison[metric] = {
                    "values": values,
                    "best_model": best_model
                }
        
        # Retrieval comparison
        retrieval_comparison = {}
        for metric in ["avg_precision_at_10", "avg_mrr"]:
            values = {}
            for model_key, result in successful_models.items():
                if metric in result.get("retrieval", {}):
                    values[model_key] = result["retrieval"][metric]
            
            if values:
                best_model = max(values.keys(), key=lambda k: values[k])
                retrieval_comparison[metric] = {
                    "values": values,
                    "best_model": best_model
                }
        
        # Overall recommendation
        recommendations = self._generate_recommendations(successful_models)
        
        return {
            "performance": performance_comparison,
            "quality": quality_comparison,
            "retrieval": retrieval_comparison,
            "recommendations": recommendations
        }
    
    def _generate_recommendations(self, model_results: Dict[str, Any]) -> Dict[str, Any]:
        """Generate recommendations based on benchmark results"""
        
        recommendations = {
            "fastest_model": None,
            "most_memory_efficient": None,
            "best_retrieval": None,
            "most_balanced": None,
            "sap_specific_recommendation": None
        }
        
        # Find fastest model
        speed_scores = {}
        for model_key, result in model_results.items():
            if "texts_per_second" in result.get("performance", {}):
                speed_scores[model_key] = result["performance"]["texts_per_second"]
        
        if speed_scores:
            recommendations["fastest_model"] = max(speed_scores.keys(), key=lambda k: speed_scores[k])
        
        # Find most memory efficient
        memory_scores = {}
        for model_key, result in model_results.items():
            if "memory_used_mb" in result.get("performance", {}):
                memory_scores[model_key] = result["performance"]["memory_used_mb"]
        
        if memory_scores:
            recommendations["most_memory_efficient"] = min(memory_scores.keys(), key=lambda k: memory_scores[k])
        
        # Find best retrieval performance
        retrieval_scores = {}
        for model_key, result in model_results.items():
            if "avg_precision_at_10" in result.get("retrieval", {}):
                retrieval_scores[model_key] = result["retrieval"]["avg_precision_at_10"]
        
        if retrieval_scores:
            recommendations["best_retrieval"] = max(retrieval_scores.keys(), key=lambda k: retrieval_scores[k])
        
        # SAP-specific recommendation
        recommendations["sap_specific_recommendation"] = self._sap_specific_recommendation(model_results)
        
        return recommendations
    
    def _sap_specific_recommendation(self, model_results: Dict[str, Any]) -> str:
        """Generate SAP-specific recommendation"""
        
        # Prioritize models that work well with mixed content (code + text)
        # CodeBERT or UnixCoder for technical content, sentence transformers for business content
        
        if "codebert" in model_results and "error" not in model_results["codebert"]:
            return "CodeBERT recommended for SAP iFlows with significant technical content (Groovy scripts, XML configurations)"
        elif "mpnet" in model_results and "error" not in model_results["mpnet"]:
            return "MPNet recommended for balanced performance across business and technical SAP content"
        elif "mini_lm" in model_results and "error" not in model_results["mini_lm"]:
            return "MiniLM recommended for fast processing of large SAP iFlow datasets"
        else:
            return "Consider using multiple specialized models for different content types"
    
    def _stratified_sample(self, chunks: List[SAP_iFlow_Chunk], sample_size: int) -> List[SAP_iFlow_Chunk]:
        """Create stratified sample maintaining component type distribution"""
        
        from collections import defaultdict
        import random
        
        # Group by component type
        type_groups = defaultdict(list)
        for chunk in chunks:
            type_groups[chunk.component_type].append(chunk)
        
        # Calculate samples per type
        total_chunks = len(chunks)
        sampled_chunks = []
        
        for comp_type, type_chunks in type_groups.items():
            type_proportion = len(type_chunks) / total_chunks
            type_sample_size = max(1, int(sample_size * type_proportion))
            type_sample_size = min(type_sample_size, len(type_chunks))
            
            sampled_chunks.extend(random.sample(type_chunks, type_sample_size))
        
        return sampled_chunks[:sample_size]
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024
        except ImportError:
            return 0.0
    
    def export_benchmark_report(self, output_path: str = "benchmark_report.json"):
        """Export benchmark results to JSON file"""
        if not self.benchmark_results:
            logger.warning("No benchmark results to export")
            return
        
        with open(output_path, 'w') as f:
            json.dump(self.benchmark_results, f, indent=2, default=str)
        
        logger.info(f"Benchmark report exported to {output_path}")
    
    def create_visualization(self, output_dir: str = "benchmark_plots"):
        """Create visualization plots for benchmark results"""
        if not self.benchmark_results:
            logger.warning("No benchmark results to visualize")
            return
        
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # Performance comparison plot
        self._plot_performance_comparison(output_dir)
        
        # Quality metrics plot
        self._plot_quality_metrics(output_dir)
        
        # Retrieval performance plot
        self._plot_retrieval_performance(output_dir)
    
    def _plot_performance_comparison(self, output_dir: str):
        """Create performance comparison plots"""
        model_results = self.benchmark_results.get("model_results", {})
        
        models = []
        speeds = []
        memory_usage = []
        
        for model_key, result in model_results.items():
            if "error" not in result:
                models.append(model_key)
                speeds.append(result.get("performance", {}).get("texts_per_second", 0))
                memory_usage.append(result.get("performance", {}).get("memory_used_mb", 0))
        
        if not models:
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Speed comparison
        ax1.bar(models, speeds)
        ax1.set_title("Processing Speed Comparison")
        ax1.set_ylabel("Texts per Second")
        ax1.tick_params(axis='x', rotation=45)
        
        # Memory usage comparison
        ax2.bar(models, memory_usage)
        ax2.set_title("Memory Usage Comparison")
        ax2.set_ylabel("Memory Used (MB)")
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/performance_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def _plot_quality_metrics(self, output_dir: str):
        """Create quality metrics plots"""
        # Implementation for quality visualization
        pass
    
    def _plot_retrieval_performance(self, output_dir: str):
        """Create retrieval performance plots"""
        # Implementation for retrieval visualization
        pass
