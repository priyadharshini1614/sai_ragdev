"""
Simplified SAP iFlow Embeddings Pipeline
Uses only basic dependencies and OpenAI API for embeddings
"""

import pandas as pd
import numpy as np
import json
import logging
import time
import os
import urllib.request
import urllib.parse
from typing import List, Dict, Any, Optional
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SimpleEmbeddingsPipeline:
    """Simplified pipeline using OpenAI embeddings"""
    
    def __init__(self, tsv_file_path: str, supabase_config: Dict[str, str], openai_api_key: str):
        self.tsv_file_path = tsv_file_path
        self.supabase_config = supabase_config
        self.openai_api_key = openai_api_key
        self.df = None
        self.connection = None
        
    def load_tsv_data(self) -> bool:
        """Load TSV data"""
        try:
            logger.info(f"Loading TSV data from: {self.tsv_file_path}")
            self.df = pd.read_csv(self.tsv_file_path, sep='\t', encoding='utf-8')
            logger.info(f"Loaded {len(self.df)} rows from TSV")
            
            # Validate required columns
            if 'chunk_text' not in self.df.columns:
                logger.error("Missing required column: chunk_text")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading TSV data: {e}")
            return False
    
    def connect_to_supabase(self) -> bool:
        """Connect to Supabase"""
        try:
            logger.info("Connecting to Supabase database...")
            self.connection = psycopg2.connect(**self.supabase_config)
            logger.info("Connected to Supabase successfully")
            return True
        except Exception as e:
            logger.error(f"Error connecting to Supabase: {e}")
            return False
    
    def setup_database(self, table_name: str = "sap_iflow_embeddings") -> bool:
        """Setup database table"""
        try:
            with self.connection.cursor() as cursor:
                # Enable pgvector
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                
                # Create table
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
                    embedding_model VARCHAR(255) DEFAULT 'openai_ada_002',
                    embedding_dimensions INTEGER DEFAULT 1536,
                    embedding VECTOR(1536),
                    metadata_json JSONB,
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
                    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
                );
                """
                
                cursor.execute(create_table_sql)
                
                # Create indexes
                indexes = [
                    f"CREATE INDEX IF NOT EXISTS idx_{table_name}_chunk_id ON {table_name} (chunk_id);",
                    f"CREATE INDEX IF NOT EXISTS idx_{table_name}_component_type ON {table_name} (component_type);",
                    f"CREATE INDEX IF NOT EXISTS idx_{table_name}_embedding_cosine ON {table_name} USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);"
                ]
                
                for index_sql in indexes:
                    try:
                        cursor.execute(index_sql)
                    except Exception as e:
                        logger.warning(f"Index creation warning: {e}")
                
                self.connection.commit()
                logger.info(f"Database setup completed for table: {table_name}")
                
            return True
            
        except Exception as e:
            logger.error(f"Error setting up database: {e}")
            self.connection.rollback()
            return False
    
    def get_openai_embedding(self, text: str) -> Optional[List[float]]:
        """Get embedding from OpenAI API"""
        url = "https://api.openai.com/v1/embeddings"
        
        data = {
            "input": text,
            "model": "text-embedding-ada-002"
        }
        
        json_data = json.dumps(data).encode('utf-8')
        
        req = urllib.request.Request(url, data=json_data)
        req.add_header('Authorization', f'Bearer {self.openai_api_key}')
        req.add_header('Content-Type', 'application/json')
        
        try:
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read().decode('utf-8'))
                return result["data"][0]["embedding"]
        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            return None
    
    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for all texts"""
        embeddings = []
        total = len(texts)
        
        logger.info(f"Generating embeddings for {total} texts...")
        
        for i, text in enumerate(texts):
            if i % 10 == 0:
                logger.info(f"Processing {i+1}/{total}")
            
            embedding = self.get_openai_embedding(text)
            if embedding:
                embeddings.append(embedding)
            else:
                # Add zero vector for failed embeddings
                embeddings.append([0.0] * 1536)
            
            # Rate limiting
            time.sleep(0.5)
        
        logger.info(f"Generated {len(embeddings)} embeddings")
        return embeddings
    
    def insert_embeddings(self, embeddings: List[List[float]], table_name: str = "sap_iflow_embeddings") -> bool:
        """Insert embeddings into database"""
        try:
            logger.info(f"Inserting {len(embeddings)} embeddings into {table_name}")
            
            batch_data = []
            for i, (_, row) in enumerate(self.df.iterrows()):
                embedding = embeddings[i]
                
                # Parse metadata if it exists
                metadata = {}
                if 'metadata_json' in row and pd.notna(row['metadata_json']):
                    try:
                        metadata = json.loads(row['metadata_json'])
                    except:
                        metadata = {}
                
                record = (
                    row.get('chunk_id', f'chunk_{i}'),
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
                    'openai_ada_002',
                    1536,
                    embedding,
                    json.dumps(metadata)
                )
                batch_data.append(record)
            
            # Insert all data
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
                updated_at = NOW()
            """
            
            with self.connection.cursor() as cursor:
                execute_values(cursor, insert_sql, batch_data, page_size=100)
                self.connection.commit()
            
            logger.info(f"Successfully inserted {len(batch_data)} embeddings")
            return True
            
        except Exception as e:
            logger.error(f"Error inserting embeddings: {e}")
            self.connection.rollback()
            return False
    
    def test_similarity_search(self, table_name: str = "sap_iflow_embeddings") -> bool:
        """Test similarity search"""
        try:
            with self.connection.cursor(cursor_factory=RealDictCursor) as cursor:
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
                
                cursor.execute(f"""
                    SELECT 
                        chunk_id,
                        chunk_text,
                        1 - (embedding <=> %s::vector) as similarity_score
                    FROM {table_name}
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT 5
                """, (sample['embedding'], sample['embedding']))
                
                results = cursor.fetchall()
                
                logger.info("Similarity search test successful")
                logger.info(f"Query: {sample['chunk_id']}")
                for i, result in enumerate(results, 1):
                    logger.info(f"  {i}. {result['chunk_id']} (similarity: {result['similarity_score']:.3f})")
                
                return True
                
        except Exception as e:
            logger.error(f"Error testing similarity search: {e}")
            return False
    
    def run_pipeline(self, table_name: str = "sap_iflow_embeddings") -> bool:
        """Run the complete pipeline"""
        try:
            logger.info("Starting SAP iFlow Embeddings Pipeline")
            
            # Step 1: Load data
            if not self.load_tsv_data():
                return False
            
            # Step 2: Connect to database
            if not self.connect_to_supabase():
                return False
            
            # Step 3: Setup database
            if not self.setup_database(table_name):
                return False
            
            # Step 4: Generate embeddings
            texts = self.df['chunk_text'].tolist()
            embeddings = self.generate_embeddings(texts)
            
            # Step 5: Insert embeddings
            if not self.insert_embeddings(embeddings, table_name):
                return False
            
            # Step 6: Test similarity search
            self.test_similarity_search(table_name)
            
            logger.info("Pipeline completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            return False
        finally:
            if self.connection:
                self.connection.close()

def main():
    """Main function"""
    
    # Configuration
    TSV_FILE_PATH = "sap_iflow_chunks.tsv"
    OPENAI_API_KEY = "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"
    
    SUPABASE_CONFIG = {
        'host': 'db.dbtkffmwrjqmmevlhddk.supabase.co',
        'port': 5432,
        'database': 'postgres',
        'user': 'postgres',
        'password': 'Saiswathi6112003'
    }
    
    # Check if TSV file exists
    if not os.path.exists(TSV_FILE_PATH):
        print(f"Error: TSV file not found: {TSV_FILE_PATH}")
        return
    
    # Check API key
    if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("your_"):
        print("Error: Please set your OpenAI API key in the script")
        return
    
    print("SAP iFlow Embeddings Pipeline (Simplified)")
    print("Using OpenAI text-embedding-ada-002 (1536 dimensions)")
    print(f"Processing file: {TSV_FILE_PATH}")
    
    # Initialize and run pipeline
    pipeline = SimpleEmbeddingsPipeline(TSV_FILE_PATH, SUPABASE_CONFIG, OPENAI_API_KEY)
    success = pipeline.run_pipeline()
    
    if success:
        print("\nPipeline completed successfully!")
        print("Your embeddings are now stored in Supabase")
        print("You can now perform semantic similarity searches")
    else:
        print("\nPipeline failed. Check logs for details.")

if __name__ == "__main__":
    main()
