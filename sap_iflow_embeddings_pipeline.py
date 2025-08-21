"""
SAP iFlow Embeddings Pipeline
Complete workflow from TSV reading to Supabase insertion with vector embeddings

This script processes SAP iFlow chunked data and generates embeddings using multiple models:
- microsoft/unixcoder-base (best for mixed code/text)
- sentence-transformers/all-MiniLM-L6-v2 (fast semantic)
- OpenAI text-embedding-ada-002 (highest quality)

Author: AI Assistant
Date: 2025-01-21
"""

# Fix for Windows terminal encoding issues
import sys
import os
if sys.platform == "win32":
    os.environ['PYTHONIOENCODING'] = 'utf-8'

import pandas as pd
import numpy as np
import json
import logging
import time
import os
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from tqdm import tqdm
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values

# AI/ML Libraries
try:
    import torch
    from transformers import AutoTokenizer, AutoModel
    from sentence_transformers import SentenceTransformer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️  Transformers not available. Install with: pip install torch transformers sentence-transformers")

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("⚠️  OpenAI not available. Install with: pip install openai")

# Configuration
from dotenv import load_dotenv
load_dotenv()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('sap_iflow_pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class EmbeddingConfig:
    """Configuration for embedding models"""
    model_name: str
    model_type: str  # 'sentence_transformer', 'unixcoder', 'openai'
    dimensions: int
    batch_size: int
    description: str

class SAP_iFlow_EmbeddingPipeline:
    """Complete pipeline for SAP iFlow embeddings processing"""
    
    def __init__(self, tsv_file_path: str, supabase_config: Dict[str, str]):
        """
        Initialize the pipeline
        
        Args:
            tsv_file_path: Path to the TSV file containing SAP iFlow chunks
            supabase_config: Dictionary with Supabase connection parameters
        """
        self.tsv_file_path = tsv_file_path
        self.supabase_config = supabase_config
        self.df = None
        self.connection = None
        
        # Available embedding models (ranked by recommendation for SAP iFlow)
        self.embedding_configs = {
            'unixcoder': EmbeddingConfig(
                model_name='microsoft/unixcoder-base',
                model_type='unixcoder',
                dimensions=768,
                batch_size=16,
                description='Best for SAP iFlow: Code-aware, handles mixed content'
            ),
            'mpnet': EmbeddingConfig(
                model_name='sentence-transformers/all-mpnet-base-v2',
                model_type='sentence_transformer',
                dimensions=768,
                batch_size=32,
                description='Balanced: Good for business descriptions and configs'
            ),
            'minilm': EmbeddingConfig(
                model_name='sentence-transformers/all-MiniLM-L6-v2',
                model_type='sentence_transformer',
                dimensions=384,
                batch_size=64,
                description='Fast: Lightweight for development/testing'
            ),
            'openai': EmbeddingConfig(
                model_name='text-embedding-ada-002',
                model_type='openai',
                dimensions=1536,
                batch_size=100,
                description='Highest quality: Best results but requires API key'
            )
        }
        
        logger.info("SAP iFlow Embedding Pipeline initialized")
    
    def load_tsv_data(self) -> bool:
        """
        Load and validate TSV data
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            logger.info(f"Loading TSV data from: {self.tsv_file_path}")
            
            # Read TSV file
            self.df = pd.read_csv(self.tsv_file_path, sep='\t', encoding='utf-8')
            
            logger.info(f"✓ Loaded {len(self.df)} rows from TSV")
            
            # Validate required columns
            required_columns = ['chunk_id', 'chunk_text']
            missing_columns = [col for col in required_columns if col not in self.df.columns]
            
            if missing_columns:
                logger.error(f"Missing required columns: {missing_columns}")
                return False
            
            # Log data statistics
            logger.info(f"Columns: {list(self.df.columns)}")
            logger.info(f"Average chunk length: {self.df['chunk_text'].str.len().mean():.0f} characters")
            
            # Check for component types if available
            if 'component_type' in self.df.columns:
                component_counts = self.df['component_type'].value_counts()
                logger.info(f"Component types: {component_counts.to_dict()}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading TSV data: {e}")
            return False
    
    def connect_to_supabase(self) -> bool:
        """
        Establish connection to Supabase PostgreSQL database
        
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            logger.info("Connecting to Supabase database...")
            
            self.connection = psycopg2.connect(
                host=self.supabase_config['host'],
                port=self.supabase_config['port'],
                database=self.supabase_config['database'],
                user=self.supabase_config['user'],
                password=self.supabase_config['password']
            )
            
            # Test connection
            with self.connection.cursor() as cursor:
                cursor.execute("SELECT version();")
                version = cursor.fetchone()[0]
                logger.info(f"✓ Connected to PostgreSQL: {version}")
            
            return True
            
        except Exception as e:
            logger.error(f"Error connecting to Supabase: {e}")
            return False
    
    def setup_database(self, model_config: EmbeddingConfig, table_name: str = "sap_iflow_embeddings") -> bool:
        """
        Create table and enable pgvector extension
        
        Args:
            model_config: Configuration for the embedding model
            table_name: Name of the table to create
            
        Returns:
            bool: True if successful, False otherwise
        """
        try:
            logger.info(f"Setting up database for {model_config.model_name}")
            
            with self.connection.cursor() as cursor:
                # Enable pgvector extension
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                logger.info("✓ pgvector extension enabled")
                
                # Create table with dynamic vector dimensions
                create_table_sql = f"""
                CREATE TABLE IF NOT EXISTS {table_name} (
                    id SERIAL PRIMARY KEY,
                    chunk_id VARCHAR(255) UNIQUE NOT NULL,
                    chunk_text TEXT NOT NULL,
                    instruction TEXT,
                    input_text TEXT,
                    output TEXT,
                    component_type VARCHAR(100),
                    file_source VARCHAR(255),
                    sap_systems TEXT,
                    technologies TEXT,
                    complexity_score INTEGER,
                    chunk_length INTEGER,
                    has_code BOOLEAN,
                    has_xml BOOLEAN,
                    has_properties BOOLEAN,
                    is_configuration BOOLEAN,
                    is_integration BOOLEAN,
                    has_error_handling BOOLEAN,
                    embedding_model VARCHAR(255) DEFAULT '{model_config.model_name}',
                    embedding_dimensions INTEGER DEFAULT {model_config.dimensions},
                    embedding VECTOR({model_config.dimensions}),
                    metadata_json JSONB,
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
                );
                """
                
                cursor.execute(create_table_sql)
                logger.info(f"✓ Table '{table_name}' created/verified")
                
                # Create indexes for performance
                indexes = [
                    f"CREATE INDEX IF NOT EXISTS idx_{table_name}_chunk_id ON {table_name} (chunk_id);",
                    f"CREATE INDEX IF NOT EXISTS idx_{table_name}_component_type ON {table_name} (component_type);",
                    f"CREATE INDEX IF NOT EXISTS idx_{table_name}_embedding_model ON {table_name} (embedding_model);",
                    f"CREATE INDEX IF NOT EXISTS idx_{table_name}_embedding_cosine ON {table_name} USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);",
                    f"CREATE INDEX IF NOT EXISTS idx_{table_name}_metadata_gin ON {table_name} USING gin (metadata_json);"
                ]
                
                for index_sql in indexes:
                    try:
                        cursor.execute(index_sql)
                    except Exception as e:
                        logger.warning(f"Index creation warning: {e}")
                
                self.connection.commit()
                logger.info("✓ Database indexes created")
                
            return True
            
        except Exception as e:
            logger.error(f"Error setting up database: {e}")
            self.connection.rollback()
            return False

class UnixCoderEmbedder:
    """UnixCoder embedding model for code-aware embeddings"""
    
    def __init__(self, model_name: str = 'microsoft/unixcoder-base'):
        """Initialize UnixCoder model"""
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("Transformers library not available")
        
        logger.info(f"Loading UnixCoder model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        logger.info("✓ UnixCoder model loaded")
    
    def encode(self, texts: List[str], batch_size: int = 16) -> np.ndarray:
        """
        Generate embeddings for texts
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for processing
            
        Returns:
            numpy array of embeddings
        """
        embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="UnixCoder encoding"):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt"
            )
            
            # Generate embeddings
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use [CLS] token embedding
                batch_embeddings = outputs.last_hidden_state[:, 0, :].numpy()
                embeddings.extend(batch_embeddings)
        
        return np.array(embeddings)

class OpenAIEmbedder:
    """OpenAI embedding model"""
    
    def __init__(self, api_key: str, model_name: str = 'text-embedding-ada-002'):
        """Initialize OpenAI embedder"""
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI library not available")
        
        openai.api_key = api_key
        self.model_name = model_name
        logger.info(f"✓ OpenAI embedder initialized: {model_name}")
    
    def encode(self, texts: List[str], batch_size: int = 100) -> np.ndarray:
        """
        Generate embeddings using OpenAI API
        
        Args:
            texts: List of texts to embed
            batch_size: Batch size for API calls
            
        Returns:
            numpy array of embeddings
        """
        embeddings = []
        
        for i in tqdm(range(0, len(texts), batch_size), desc="OpenAI encoding"):
            batch_texts = texts[i:i + batch_size]
            
            try:
                response = openai.Embedding.create(
                    input=batch_texts,
                    model=self.model_name
                )
                
                batch_embeddings = [item['embedding'] for item in response['data']]
                embeddings.extend(batch_embeddings)
                
                # Rate limiting
                time.sleep(0.1)
                
            except Exception as e:
                logger.error(f"OpenAI API error for batch {i//batch_size + 1}: {e}")
                # Add zero embeddings for failed batch
                embeddings.extend([[0.0] * 1536 for _ in batch_texts])
        
        return np.array(embeddings)

    def generate_embeddings(self, model_key: str, texts: List[str]) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Generate embeddings using specified model

        Args:
            model_key: Key for the embedding model to use
            texts: List of texts to embed

        Returns:
            Tuple of (embeddings array, performance metrics)
        """
        if model_key not in self.embedding_configs:
            raise ValueError(f"Unknown model key: {model_key}")

        config = self.embedding_configs[model_key]
        logger.info(f"Generating embeddings with {config.model_name}")

        start_time = time.time()

        try:
            if config.model_type == 'sentence_transformer':
                if not TRANSFORMERS_AVAILABLE:
                    raise ImportError("Transformers library not available")

                model = SentenceTransformer(config.model_name)
                embeddings = model.encode(texts, batch_size=config.batch_size, show_progress_bar=True)

            elif config.model_type == 'unixcoder':
                embedder = UnixCoderEmbedder(config.model_name)
                embeddings = embedder.encode(texts, config.batch_size)

            elif config.model_type == 'openai':
                api_key = os.getenv('OPENAI_API_KEY')
                if not api_key:
                    raise ValueError("OPENAI_API_KEY not found in environment variables")

                embedder = OpenAIEmbedder(api_key, config.model_name)
                embeddings = embedder.encode(texts, config.batch_size)

            else:
                raise ValueError(f"Unknown model type: {config.model_type}")

            end_time = time.time()
            processing_time = end_time - start_time

            # Performance metrics
            metrics = {
                'model_name': config.model_name,
                'model_type': config.model_type,
                'num_texts': len(texts),
                'processing_time': processing_time,
                'texts_per_second': len(texts) / processing_time,
                'dimensions': config.dimensions,
                'embedding_shape': embeddings.shape
            }

            logger.info(f"✓ Generated {len(embeddings)} embeddings in {processing_time:.2f}s")
            logger.info(f"  Speed: {metrics['texts_per_second']:.1f} texts/sec")
            logger.info(f"  Dimensions: {config.dimensions}")

            return embeddings, metrics

        except Exception as e:
            logger.error(f"Error generating embeddings: {e}")
            raise

    def batch_insert_embeddings(self, embeddings: np.ndarray, model_config: EmbeddingConfig,
                               table_name: str = "sap_iflow_embeddings", batch_size: int = 100) -> bool:
        """
        Insert embeddings into Supabase in batches

        Args:
            embeddings: Array of embeddings
            model_config: Configuration for the embedding model
            table_name: Name of the table to insert into
            batch_size: Number of records per batch

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            logger.info(f"Inserting {len(embeddings)} embeddings into {table_name}")

            total_inserted = 0

            for i in tqdm(range(0, len(self.df), batch_size), desc="Inserting batches"):
                batch_df = self.df.iloc[i:i + batch_size]
                batch_embeddings = embeddings[i:i + batch_size]

                # Prepare batch data
                batch_data = []
                for idx, (_, row) in enumerate(batch_df.iterrows()):
                    embedding_list = batch_embeddings[idx].tolist()

                    # Parse metadata if it exists
                    metadata = {}
                    if 'metadata_json' in row and pd.notna(row['metadata_json']):
                        try:
                            metadata = json.loads(row['metadata_json'])
                        except:
                            metadata = {}

                    record = (
                        row.get('chunk_id', f'chunk_{i + idx}'),
                        row.get('chunk_text', ''),
                        row.get('instruction', ''),
                        row.get('input_text', ''),
                        row.get('output', ''),
                        row.get('component_type', ''),
                        row.get('file_source', ''),
                        row.get('sap_systems', ''),
                        row.get('technologies', ''),
                        row.get('complexity_score', 1),
                        row.get('chunk_length', len(row.get('chunk_text', ''))),
                        row.get('has_code', False),
                        row.get('has_xml', False),
                        row.get('has_properties', False),
                        row.get('is_configuration', False),
                        row.get('is_integration', False),
                        row.get('has_error_handling', False),
                        model_config.model_name,
                        model_config.dimensions,
                        embedding_list,
                        json.dumps(metadata)
                    )
                    batch_data.append(record)

                # Insert batch
                insert_sql = f"""
                INSERT INTO {table_name} (
                    chunk_id, chunk_text, instruction, input_text, output, component_type,
                    file_source, sap_systems, technologies, complexity_score, chunk_length,
                    has_code, has_xml, has_properties, is_configuration, is_integration,
                    has_error_handling, embedding_model, embedding_dimensions, embedding, metadata_json
                ) VALUES %s
                ON CONFLICT (chunk_id) DO UPDATE SET
                    chunk_text = EXCLUDED.chunk_text,
                    embedding = EXCLUDED.embedding,
                    embedding_model = EXCLUDED.embedding_model,
                    updated_at = NOW()
                """

                with self.connection.cursor() as cursor:
                    execute_values(cursor, insert_sql, batch_data, page_size=batch_size)
                    self.connection.commit()

                total_inserted += len(batch_data)

                if (i // batch_size + 1) % 10 == 0:
                    logger.info(f"Inserted {total_inserted} records so far...")

            logger.info(f"✓ Successfully inserted {total_inserted} embeddings")
            return True

        except Exception as e:
            logger.error(f"Error inserting embeddings: {e}")
            self.connection.rollback()
            return False

    def test_similarity_search(self, table_name: str = "sap_iflow_embeddings", limit: int = 5) -> bool:
        """
        Test similarity search functionality

        Args:
            table_name: Name of the table to test
            limit: Number of results to return

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            logger.info("Testing similarity search...")

            with self.connection.cursor(cursor_factory=RealDictCursor) as cursor:
                # Get a sample embedding
                cursor.execute(f"""
                    SELECT chunk_id, chunk_text, embedding
                    FROM {table_name}
                    WHERE embedding IS NOT NULL
                    LIMIT 1
                """)

                sample = cursor.fetchone()
                if not sample:
                    logger.warning("No embeddings found for testing")
                    return False

                # Perform similarity search
                cursor.execute(f"""
                    SELECT
                        chunk_id,
                        chunk_text,
                        component_type,
                        1 - (embedding <=> %s::vector) as similarity_score
                    FROM {table_name}
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """, (sample['embedding'], sample['embedding'], limit))

                results = cursor.fetchall()

                logger.info(f"✓ Similarity search test successful")
                logger.info(f"Query: {sample['chunk_id']}")
                logger.info("Top similar chunks:")

                for i, result in enumerate(results, 1):
                    logger.info(f"  {i}. {result['chunk_id']} (similarity: {result['similarity_score']:.3f})")
                    logger.info(f"     {result['chunk_text'][:100]}...")

                return True

        except Exception as e:
            logger.error(f"Error testing similarity search: {e}")
            return False

    def run_pipeline(self, model_key: str = 'unixcoder', table_name: str = "sap_iflow_embeddings") -> bool:
        """
        Run the complete pipeline

        Args:
            model_key: Key for the embedding model to use
            table_name: Name of the table to create/use

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            logger.info("Starting SAP iFlow Embeddings Pipeline")

            # Step 1: Load TSV data
            if not self.load_tsv_data():
                return False

            # Step 2: Connect to Supabase
            if not self.connect_to_supabase():
                return False

            # Step 3: Setup database
            config = self.embedding_configs[model_key]
            if not self.setup_database(config, table_name):
                return False

            # Step 4: Generate embeddings
            texts = self.df['chunk_text'].tolist()
            embeddings, metrics = self.generate_embeddings(model_key, texts)

            # Step 5: Insert embeddings
            if not self.batch_insert_embeddings(embeddings, config, table_name):
                return False

            # Step 6: Test similarity search
            self.test_similarity_search(table_name)

            # Step 7: Log final statistics
            logger.info("Pipeline completed successfully!")
            logger.info(f"Model used: {config.model_name}")
            logger.info(f"Records processed: {len(self.df)}")
            logger.info(f"Embedding dimensions: {config.dimensions}")
            logger.info(f"Processing speed: {metrics['texts_per_second']:.1f} texts/sec")

            return True

        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            return False
        finally:
            if self.connection:
                self.connection.close()
                logger.info("Database connection closed")

def main():
    """Main function to run the pipeline"""

    # Configuration
    TSV_FILE_PATH = "sap_iflow_chunks.tsv"  # Update this path

    SUPABASE_CONFIG = {
        'host': os.getenv('DB_HOST', 'db.dbtkffmwrjqmmevlhddk.supabase.co'),
        'port': int(os.getenv('DB_PORT', 5432)),
        'database': os.getenv('DB_NAME', 'postgres'),
        'user': os.getenv('DB_USER', 'postgres'),
        'password': os.getenv('DB_PASSWORD', 'Saiswathi6112003')
    }

    # Initialize pipeline
    pipeline = SAP_iFlow_EmbeddingPipeline(TSV_FILE_PATH, SUPABASE_CONFIG)

    # Display available models
    print("Available Embedding Models for SAP iFlow:")
    print("=" * 60)
    for key, config in pipeline.embedding_configs.items():
        print(f"{key:12} | {config.model_name:35} | {config.dimensions:4}D | {config.description}")
    print("=" * 60)

    # Get user choice
    print("\nRecommended models for SAP iFlow:")
    print("1. 'unixcoder' - Best for mixed code/text content (RECOMMENDED)")
    print("2. 'mpnet' - Good balance of quality and speed")
    print("3. 'minilm' - Fastest for development/testing")
    print("4. 'openai' - Highest quality (requires API key)")

    model_choice = input("\nEnter model key (default: unixcoder): ").strip() or 'unixcoder'

    if model_choice not in pipeline.embedding_configs:
        print(f"Invalid model choice. Using default: unixcoder")
        model_choice = 'unixcoder'

    # Run pipeline
    success = pipeline.run_pipeline(model_choice)

    if success:
        print("\nSAP iFlow Embeddings Pipeline completed successfully!")
        print("\nNext steps:")
        print("1. Test similarity search in your Supabase dashboard")
        print("2. Build RAG applications using the embedded data")
        print("3. Create semantic search interfaces")
    else:
        print("\nPipeline failed. Check logs for details.")

if __name__ == "__main__":
    main()
