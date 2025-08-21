"""
Upload SAP iFlow embeddings directly to Supabase vector database
Reads credentials from .env file
"""

import os
import json
import csv
import logging
import time
from typing import List, Dict, Any
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class SupabaseVectorUploader:
    """Upload embeddings to Supabase vector database"""
    
    def __init__(self):
        """Initialize with credentials from .env file"""
        
        # Get Supabase credentials from .env
        self.supabase_url = os.getenv('SUPABASE_URL')
        self.supabase_key = os.getenv('SUPABASE_ANON_KEY')
        self.db_password = os.getenv('SUPABASE_DB_PASSWORD')
        
        # Extract database details from URL
        if self.supabase_url:
            # Extract project reference from URL like https://dbtkffmwrjqmmevlhddk.supabase.co
            self.project_ref = self.supabase_url.replace('https://', '').replace('.supabase.co', '')
            self.db_host = f'db.{self.project_ref}.supabase.co'
        else:
            self.project_ref = None
            self.db_host = None
        
        self.connection = None
        
        logger.info("Supabase Vector Uploader initialized")
        
    def validate_credentials(self) -> bool:
        """Validate that all required credentials are available"""
        
        logger.info("Validating Supabase credentials...")
        
        if not self.supabase_url:
            logger.error("SUPABASE_URL not found in .env file")
            return False

        if not self.supabase_key:
            logger.error("SUPABASE_ANON_KEY not found in .env file")
            return False

        if not self.db_password:
            logger.error("SUPABASE_DB_PASSWORD not found in .env file")
            return False

        logger.info(f"OK Supabase URL: {self.supabase_url}")
        logger.info(f"OK Project Reference: {self.project_ref}")
        logger.info(f"OK Database Host: {self.db_host}")
        logger.info("OK All credentials found")
        
        return True
    
    def connect_to_database(self) -> bool:
        """Connect to Supabase PostgreSQL database"""
        
        try:
            logger.info("Connecting to Supabase database...")
            
            self.connection = psycopg2.connect(
                host=self.db_host,
                port=5432,
                database='postgres',
                user='postgres',
                password=self.db_password
            )
            
            # Test connection
            with self.connection.cursor() as cursor:
                cursor.execute("SELECT version();")
                version = cursor.fetchone()[0]
                logger.info(f"OK Connected to PostgreSQL: {version[:50]}...")
            
            return True
            
        except Exception as e:
            logger.error(f"Error connecting to Supabase: {e}")
            return False
    
    def setup_vector_database(self) -> bool:
        """Setup pgvector extension and create table"""
        
        try:
            logger.info("Setting up vector database...")
            
            with self.connection.cursor() as cursor:
                # Enable pgvector extension
                cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                logger.info("OK pgvector extension enabled")

                # Create table for embeddings
                create_table_sql = """
                CREATE TABLE IF NOT EXISTS sap_iflow_embeddings (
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
                logger.info("OK Table 'sap_iflow_embeddings' created/verified")
                
                # Create indexes for performance
                indexes = [
                    "CREATE INDEX IF NOT EXISTS idx_sap_iflow_chunk_id ON sap_iflow_embeddings (chunk_id);",
                    "CREATE INDEX IF NOT EXISTS idx_sap_iflow_component_type ON sap_iflow_embeddings (component_type);",
                    "CREATE INDEX IF NOT EXISTS idx_sap_iflow_embedding_cosine ON sap_iflow_embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);"
                ]
                
                for index_sql in indexes:
                    try:
                        cursor.execute(index_sql)
                    except Exception as e:
                        logger.warning(f"Index creation warning: {e}")
                
                self.connection.commit()
                logger.info("OK Database indexes created")
                
            return True
            
        except Exception as e:
            logger.error(f"Error setting up database: {e}")
            self.connection.rollback()
            return False
    
    def load_embeddings_from_file(self, file_path: str) -> List[Dict[str, Any]]:
        """Load embeddings from TSV file"""
        
        try:
            logger.info(f"Loading embeddings from: {file_path}")
            
            if not os.path.exists(file_path):
                logger.error(f"File not found: {file_path}")
                return []
            
            embeddings_data = []
            
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f, delimiter='\t')
                
                for row in reader:
                    # Parse embedding vector
                    embedding_str = row.get('embedding_vector', '[]')
                    try:
                        embedding = json.loads(embedding_str)
                        if len(embedding) != 1536:
                            logger.warning(f"Invalid embedding dimension for {row.get('chunk_id')}: {len(embedding)}")
                            continue
                    except:
                        logger.warning(f"Could not parse embedding for {row.get('chunk_id')}")
                        continue
                    
                    # Prepare data for database
                    data = {
                        'chunk_id': row.get('chunk_id', ''),
                        'chunk_text': row.get('chunk_text', ''),
                        'instruction': row.get('instruction', ''),
                        'input_text': row.get('input_text', ''),
                        'output': row.get('output', ''),
                        'component_type': row.get('component_type', ''),
                        'file_source': row.get('file_source', ''),
                        'sap_systems': row.get('sap_systems', ''),
                        'technologies': row.get('technologies', ''),
                        'complexity_score': int(row.get('complexity_score', 1)),
                        'chunk_length': int(row.get('chunk_length', 0)),
                        'has_code': row.get('has_code', 'false').lower() == 'true',
                        'has_xml': row.get('has_xml', 'false').lower() == 'true',
                        'has_properties': row.get('has_properties', 'false').lower() == 'true',
                        'is_configuration': row.get('is_configuration', 'false').lower() == 'true',
                        'is_integration': row.get('is_integration', 'false').lower() == 'true',
                        'has_error_handling': row.get('has_error_handling', 'false').lower() == 'true',
                        'embedding_model': row.get('embedding_model', 'openai_ada_002'),
                        'embedding_dimensions': int(row.get('embedding_dimensions', 1536)),
                        'embedding': embedding,
                        'metadata_json': json.loads(row.get('metadata_json', '{}'))
                    }
                    
                    embeddings_data.append(data)
            
            logger.info(f"✓ Loaded {len(embeddings_data)} embeddings from file")
            return embeddings_data
            
        except Exception as e:
            logger.error(f"Error loading embeddings: {e}")
            return []
    
    def upload_embeddings(self, embeddings_data: List[Dict[str, Any]], batch_size: int = 50) -> bool:
        """Upload embeddings to Supabase in batches"""
        
        try:
            logger.info(f"Uploading {len(embeddings_data)} embeddings to Supabase...")
            
            total_uploaded = 0
            
            for i in range(0, len(embeddings_data), batch_size):
                batch = embeddings_data[i:i + batch_size]
                
                # Prepare batch data for insertion
                batch_values = []
                for data in batch:
                    values = (
                        data['chunk_id'],
                        data['chunk_text'],
                        data['instruction'],
                        data['input_text'],
                        data['output'],
                        data['component_type'],
                        data['file_source'],
                        data['sap_systems'],
                        data['technologies'],
                        data['complexity_score'],
                        data['chunk_length'],
                        data['has_code'],
                        data['has_xml'],
                        data['has_properties'],
                        data['is_configuration'],
                        data['is_integration'],
                        data['has_error_handling'],
                        data['embedding_model'],
                        data['embedding_dimensions'],
                        data['embedding'],
                        json.dumps(data['metadata_json'])
                    )
                    batch_values.append(values)
                
                # Insert batch
                insert_sql = """
                INSERT INTO sap_iflow_embeddings (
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
                    execute_values(cursor, insert_sql, batch_values, page_size=batch_size)
                    self.connection.commit()
                
                total_uploaded += len(batch)
                logger.info(f"Uploaded batch {i//batch_size + 1}: {total_uploaded}/{len(embeddings_data)} embeddings")
                
                # Small delay to avoid overwhelming the database
                time.sleep(0.1)
            
            logger.info(f"✓ Successfully uploaded {total_uploaded} embeddings to Supabase")
            return True
            
        except Exception as e:
            logger.error(f"Error uploading embeddings: {e}")
            self.connection.rollback()
            return False
    
    def test_similarity_search(self) -> bool:
        """Test similarity search functionality"""
        
        try:
            logger.info("Testing similarity search...")
            
            with self.connection.cursor(cursor_factory=RealDictCursor) as cursor:
                # Get a sample embedding
                cursor.execute("""
                    SELECT chunk_id, chunk_text, embedding 
                    FROM sap_iflow_embeddings 
                    WHERE embedding IS NOT NULL 
                    LIMIT 1
                """)
                
                sample = cursor.fetchone()
                if not sample:
                    logger.warning("No embeddings found for testing")
                    return False
                
                # Perform similarity search
                cursor.execute("""
                    SELECT 
                        chunk_id,
                        chunk_text,
                        component_type,
                        1 - (embedding <=> %s::vector) as similarity_score
                    FROM sap_iflow_embeddings
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT 5
                """, (sample['embedding'], sample['embedding']))
                
                results = cursor.fetchall()
                
                logger.info("✓ Similarity search test successful")
                logger.info(f"Query: {sample['chunk_id']}")
                logger.info("Top similar chunks:")
                
                for i, result in enumerate(results, 1):
                    logger.info(f"  {i}. {result['chunk_id']} (similarity: {result['similarity_score']:.3f})")
                    logger.info(f"     {result['chunk_text'][:100]}...")
                
                return True
                
        except Exception as e:
            logger.error(f"Error testing similarity search: {e}")
            return False
    
    def get_upload_stats(self) -> Dict[str, Any]:
        """Get statistics about uploaded data"""
        
        try:
            with self.connection.cursor(cursor_factory=RealDictCursor) as cursor:
                # Get basic stats
                cursor.execute("""
                    SELECT 
                        COUNT(*) as total_chunks,
                        COUNT(embedding) as chunks_with_embeddings,
                        AVG(chunk_length) as avg_chunk_length
                    FROM sap_iflow_embeddings
                """)
                
                stats = cursor.fetchone()
                
                # Get component type distribution
                cursor.execute("""
                    SELECT component_type, COUNT(*) as count
                    FROM sap_iflow_embeddings
                    GROUP BY component_type
                    ORDER BY count DESC
                """)
                
                component_stats = cursor.fetchall()
                
                return {
                    'total_chunks': stats['total_chunks'],
                    'chunks_with_embeddings': stats['chunks_with_embeddings'],
                    'avg_chunk_length': stats['avg_chunk_length'],
                    'component_distribution': {row['component_type']: row['count'] for row in component_stats}
                }
                
        except Exception as e:
            logger.error(f"Error getting stats: {e}")
            return {}

def main():
    """Main function to upload embeddings to Supabase"""
    
    print("=== SAP iFlow Embeddings - Supabase Upload ===")
    
    # Initialize uploader
    uploader = SupabaseVectorUploader()
    
    # Validate credentials
    if not uploader.validate_credentials():
        print("ERROR: Invalid credentials. Please check your .env file.")
        return

    # Connect to database
    if not uploader.connect_to_database():
        print("ERROR: Could not connect to Supabase database.")
        return
    
    try:
        # Setup database
        if not uploader.setup_vector_database():
            print("ERROR: Could not setup vector database.")
            return

        # Check for embeddings file
        embeddings_file = "sap_iflow_embeddings_output.tsv"

        if not os.path.exists(embeddings_file):
            print(f"ERROR: Embeddings file not found: {embeddings_file}")
            print("Please wait for the embedding generation to complete first.")
            print("Run: python minimal_pipeline.py")
            return

        # Load embeddings
        embeddings_data = uploader.load_embeddings_from_file(embeddings_file)

        if not embeddings_data:
            print("ERROR: No valid embeddings found in file.")
            return

        # Upload embeddings
        if not uploader.upload_embeddings(embeddings_data):
            print("ERROR: Failed to upload embeddings.")
            return
        
        # Test similarity search
        uploader.test_similarity_search()
        
        # Get and display stats
        stats = uploader.get_upload_stats()
        if stats:
            print(f"\n=== Upload Statistics ===")
            print(f"Total chunks: {stats['total_chunks']}")
            print(f"Chunks with embeddings: {stats['chunks_with_embeddings']}")
            print(f"Average chunk length: {stats['avg_chunk_length']:.0f} characters")
            print(f"Component distribution: {stats['component_distribution']}")
        
        print("\nSUCCESS: SAP iFlow embeddings successfully uploaded to Supabase!")
        print("\nNext steps:")
        print("1. Test similarity search in your Supabase dashboard")
        print("2. Build RAG applications using the embedded data")
        print("3. Create semantic search interfaces")
        
    finally:
        if uploader.connection:
            uploader.connection.close()
            logger.info("Database connection closed")

if __name__ == "__main__":
    main()
