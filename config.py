"""
Configuration management for SAP iFlow RAG Pipeline
"""
import os
from typing import Dict, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class Config:
    """Configuration class for the SAP iFlow RAG pipeline"""
    
    # Supabase Configuration
    SUPABASE_URL = os.getenv("SUPABASE_URL")
    SUPABASE_KEY = os.getenv("SUPABASE_KEY")
    SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")
    SUPABASE_ANON_KEY = os.getenv("SUPABASE_ANON_KEY")
    
    # Database Configuration
    DB_HOST = os.getenv("DB_HOST")
    DB_PORT = int(os.getenv("DB_PORT", 5432))
    DB_NAME = os.getenv("DB_NAME")
    DB_USER = os.getenv("DB_USER")
    DB_PASSWORD = os.getenv("DB_PASSWORD")
    
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    COHERE_API_KEY = os.getenv("COHERE_API_KEY")
    
    # Model Configuration
    DEFAULT_EMBEDDING_MODEL = os.getenv("DEFAULT_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    MAX_CHUNK_SIZE = int(os.getenv("MAX_CHUNK_SIZE", 512))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 50))
    
    # Retrieval Configuration
    TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", 5))
    SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", 0.7))
    
    # Environment
    ENVIRONMENT = os.getenv("ENVIRONMENT", "development")
    DEBUG = os.getenv("DEBUG", "true").lower() == "true"
    LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
    
    # Embedding Models Configuration
    EMBEDDING_MODELS = {
        "sentence_transformers_mini": {
            "model_name": "sentence-transformers/all-MiniLM-L6-v2",
            "dimensions": 384,
            "description": "Fast, lightweight semantic embeddings"
        },
        "sentence_transformers_mpnet": {
            "model_name": "sentence-transformers/all-mpnet-base-v2", 
            "dimensions": 768,
            "description": "High-quality semantic embeddings"
        },
        "codebert": {
            "model_name": "microsoft/codebert-base",
            "dimensions": 768,
            "description": "Code-aware embeddings for technical content"
        },
        "openai_ada": {
            "model_name": "text-embedding-ada-002",
            "dimensions": 1536,
            "description": "OpenAI's high-quality embeddings"
        },
        "unixcoder": {
            "model_name": "microsoft/unixcoder-base",
            "dimensions": 768,
            "description": "Code-specific embeddings"
        }
    }
    
    @classmethod
    def get_db_connection_string(cls) -> str:
        """Get PostgreSQL connection string"""
        return f"postgresql://{cls.DB_USER}:{cls.DB_PASSWORD}@{cls.DB_HOST}:{cls.DB_PORT}/{cls.DB_NAME}"
    
    @classmethod
    def validate_config(cls) -> Dict[str, Any]:
        """Validate configuration and return status"""
        issues = []
        
        if not cls.SUPABASE_URL:
            issues.append("SUPABASE_URL not set")
        if not cls.SUPABASE_KEY:
            issues.append("SUPABASE_KEY not set")
        if not cls.OPENAI_API_KEY:
            issues.append("OPENAI_API_KEY not set")
            
        return {
            "valid": len(issues) == 0,
            "issues": issues
        }

# Global config instance
config = Config()
