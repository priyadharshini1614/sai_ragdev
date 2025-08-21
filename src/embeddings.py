"""
Embedding generation system for SAP iFlow chunks
Supports multiple embedding models with performance benchmarking
"""
import time
import logging
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from abc import ABC, abstractmethod
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel
import openai
from config import config

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingModel(ABC):
    """Abstract base class for embedding models"""
    
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.dimensions = 0
        self.model = None
        
    @abstractmethod
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts to embeddings"""
        pass
    
    @abstractmethod
    def load_model(self):
        """Load the embedding model"""
        pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        return {
            "model_name": self.model_name,
            "dimensions": self.dimensions,
            "type": self.__class__.__name__
        }

class SentenceTransformerModel(EmbeddingModel):
    """Sentence Transformers embedding model"""
    
    def __init__(self, model_name: str):
        super().__init__(model_name)
        self.load_model()
    
    def load_model(self):
        """Load SentenceTransformer model"""
        try:
            logger.info(f"Loading SentenceTransformer model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            self.dimensions = self.model.get_sentence_embedding_dimension()
            logger.info(f"Model loaded successfully. Dimensions: {self.dimensions}")
        except Exception as e:
            logger.error(f"Error loading SentenceTransformer model: {e}")
            raise
    
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts using SentenceTransformer"""
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
            return embeddings
        except Exception as e:
            logger.error(f"Error encoding texts: {e}")
            raise

class CodeBERTModel(EmbeddingModel):
    """CodeBERT embedding model for code-aware embeddings"""
    
    def __init__(self, model_name: str = "microsoft/codebert-base"):
        super().__init__(model_name)
        self.tokenizer = None
        self.load_model()
    
    def load_model(self):
        """Load CodeBERT model and tokenizer"""
        try:
            logger.info(f"Loading CodeBERT model: {self.model_name}")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name)
            self.dimensions = self.model.config.hidden_size
            logger.info(f"CodeBERT model loaded successfully. Dimensions: {self.dimensions}")
        except Exception as e:
            logger.error(f"Error loading CodeBERT model: {e}")
            raise
    
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts using CodeBERT"""
        try:
            embeddings = []
            batch_size = 8  # Process in smaller batches to avoid memory issues
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                
                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt"
                )
                
                # Get embeddings
                with torch.no_grad():
                    outputs = self.model(**inputs)
                    # Use [CLS] token embedding
                    batch_embeddings = outputs.last_hidden_state[:, 0, :].numpy()
                    embeddings.extend(batch_embeddings)
            
            return np.array(embeddings)
        except Exception as e:
            logger.error(f"Error encoding texts with CodeBERT: {e}")
            raise

class OpenAIEmbeddingModel(EmbeddingModel):
    """OpenAI embedding model"""
    
    def __init__(self, model_name: str = "text-embedding-ada-002"):
        super().__init__(model_name)
        self.dimensions = 1536  # Ada-002 dimensions
        openai.api_key = config.OPENAI_API_KEY
        if not openai.api_key:
            raise ValueError("OpenAI API key not found in configuration")
    
    def load_model(self):
        """OpenAI models don't need explicit loading"""
        logger.info(f"OpenAI embedding model ready: {self.model_name}")
    
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts using OpenAI API"""
        try:
            embeddings = []
            batch_size = 100  # OpenAI allows larger batches
            
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]
                
                response = openai.Embedding.create(
                    input=batch_texts,
                    model=self.model_name
                )
                
                batch_embeddings = [item['embedding'] for item in response['data']]
                embeddings.extend(batch_embeddings)
                
                # Add small delay to respect rate limits
                time.sleep(0.1)
            
            return np.array(embeddings)
        except Exception as e:
            logger.error(f"Error encoding texts with OpenAI: {e}")
            raise

class EmbeddingGenerator:
    """Main embedding generator class with benchmarking capabilities"""
    
    def __init__(self):
        self.models: Dict[str, EmbeddingModel] = {}
        self.benchmarks: Dict[str, Dict[str, Any]] = {}
    
    def add_model(self, model_key: str, model: EmbeddingModel):
        """Add an embedding model"""
        self.models[model_key] = model
        logger.info(f"Added model: {model_key} ({model.model_name})")
    
    def initialize_default_models(self):
        """Initialize default embedding models"""
        try:
            # Sentence Transformers models
            self.add_model("mini_lm", SentenceTransformerModel("sentence-transformers/all-MiniLM-L6-v2"))
            self.add_model("mpnet", SentenceTransformerModel("sentence-transformers/all-mpnet-base-v2"))
            
            # CodeBERT model
            self.add_model("codebert", CodeBERTModel("microsoft/codebert-base"))
            
            # OpenAI model (if API key available)
            if config.OPENAI_API_KEY:
                self.add_model("openai_ada", OpenAIEmbeddingModel("text-embedding-ada-002"))
            
            logger.info(f"Initialized {len(self.models)} embedding models")
            
        except Exception as e:
            logger.error(f"Error initializing models: {e}")
            raise
    
    def generate_embeddings(self, texts: List[str], model_key: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Generate embeddings with performance tracking"""
        if model_key not in self.models:
            raise ValueError(f"Model {model_key} not found. Available models: {list(self.models.keys())}")
        
        model = self.models[model_key]
        
        # Performance tracking
        start_time = time.time()
        start_memory = self._get_memory_usage()
        
        try:
            embeddings = model.encode(texts)
            
            end_time = time.time()
            end_memory = self._get_memory_usage()
            
            # Calculate metrics
            processing_time = end_time - start_time
            memory_used = end_memory - start_memory
            texts_per_second = len(texts) / processing_time if processing_time > 0 else 0
            
            benchmark = {
                "model_name": model.model_name,
                "num_texts": len(texts),
                "processing_time": processing_time,
                "texts_per_second": texts_per_second,
                "memory_used_mb": memory_used,
                "dimensions": model.dimensions,
                "embedding_shape": embeddings.shape
            }
            
            self.benchmarks[model_key] = benchmark
            
            logger.info(f"Generated embeddings for {len(texts)} texts using {model_key}")
            logger.info(f"Processing time: {processing_time:.2f}s, Speed: {texts_per_second:.2f} texts/sec")
            
            return embeddings, benchmark
            
        except Exception as e:
            logger.error(f"Error generating embeddings with {model_key}: {e}")
            raise
    
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        try:
            import psutil
            process = psutil.Process()
            return process.memory_info().rss / 1024 / 1024
        except ImportError:
            return 0.0
    
    def compare_models(self, texts: List[str], model_keys: Optional[List[str]] = None) -> Dict[str, Any]:
        """Compare multiple embedding models"""
        if model_keys is None:
            model_keys = list(self.models.keys())
        
        results = {}
        
        for model_key in model_keys:
            if model_key in self.models:
                try:
                    embeddings, benchmark = self.generate_embeddings(texts, model_key)
                    results[model_key] = {
                        "embeddings": embeddings,
                        "benchmark": benchmark,
                        "success": True
                    }
                except Exception as e:
                    results[model_key] = {
                        "error": str(e),
                        "success": False
                    }
                    logger.error(f"Failed to generate embeddings for {model_key}: {e}")
        
        return results
    
    def get_benchmark_summary(self) -> Dict[str, Any]:
        """Get summary of all benchmarks"""
        if not self.benchmarks:
            return {"message": "No benchmarks available"}
        
        summary = {
            "models_tested": len(self.benchmarks),
            "benchmarks": self.benchmarks
        }
        
        # Find best performing models
        if len(self.benchmarks) > 1:
            fastest_model = max(self.benchmarks.keys(), 
                              key=lambda k: self.benchmarks[k].get('texts_per_second', 0))
            lowest_memory = min(self.benchmarks.keys(),
                              key=lambda k: self.benchmarks[k].get('memory_used_mb', float('inf')))
            
            summary["fastest_model"] = fastest_model
            summary["lowest_memory_model"] = lowest_memory
        
        return summary
