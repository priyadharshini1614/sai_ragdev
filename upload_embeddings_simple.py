"""
Simple upload script for SAP iFlow embeddings to Supabase
Uses your existing .env file variables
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

def load_embeddings_from_file(file_path: str) -> List[Dict[str, Any]]:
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
        
        logger.info(f"Loaded {len(embeddings_data)} embeddings from file")
        return embeddings_data
        
    except Exception as e:
        logger.error(f"Error loading embeddings: {e}")
        return []

def connect_to_database():
    """Connect to Supabase using .env variables"""
    
    try:
        # Get database credentials from .env
        db_host = os.getenv('DB_HOST')
        db_port = int(os.getenv('DB_PORT', 5432))
        db_name = os.getenv('DB_NAME', 'postgres')
        db_user = os.getenv('DB_USER', 'postgres')
        db_password = os.getenv('DB_PASSWORD')
        
        logger.info("Connecting to Supabase database...")
        logger.info(f"Host: {db_host}")
        logger.info(f"Port: {db_port}")
        logger.info(f"Database: {db_name}")
        logger.info(f"User: {db_user}")
        
        if not db_password or db_password.startswith('your_'):
            logger.error("Database password not set in .env file")
            return None
        
        connection = psycopg2.connect(
            host=db_host,
            port=db_port,
            database=db_name,
            user=db_user,
            password=db_password
        )
        
        # Test connection
        with connection.cursor() as cursor:
            cursor.execute("SELECT version();")
            version = cursor.fetchone()[0]
            logger.info(f"Connected to PostgreSQL: {version[:50]}...")
        
        return connection
        
    except Exception as e:
        logger.error(f"Error connecting to database: {e}")
        return None

def setup_database(connection):
    """Setup pgvector extension and create table"""
    
    try:
        logger.info("Setting up vector database...")
        
        with connection.cursor() as cursor:
            # Enable pgvector extension
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            logger.info("pgvector extension enabled")
            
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
            logger.info("Table 'sap_iflow_embeddings' created/verified")
            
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
            
            connection.commit()
            logger.info("Database indexes created")
            
        return True
        
    except Exception as e:
        logger.error(f"Error setting up database: {e}")
        connection.rollback()
        return False

def upload_embeddings(connection, embeddings_data: List[Dict[str, Any]], batch_size: int = 50):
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
            
            with connection.cursor() as cursor:
                execute_values(cursor, insert_sql, batch_values, page_size=batch_size)
                connection.commit()
            
            total_uploaded += len(batch)
            logger.info(f"Uploaded batch {i//batch_size + 1}: {total_uploaded}/{len(embeddings_data)} embeddings")
            
            # Small delay to avoid overwhelming the database
            time.sleep(0.1)
        
        logger.info(f"Successfully uploaded {total_uploaded} embeddings to Supabase")
        return True
        
    except Exception as e:
        logger.error(f"Error uploading embeddings: {e}")
        connection.rollback()
        return False

def test_similarity_search(connection):
    """Test similarity search functionality"""
    
    try:
        logger.info("Testing similarity search...")
        
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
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
            
            logger.info("Similarity search test successful")
            logger.info(f"Query: {sample['chunk_id']}")
            logger.info("Top similar chunks:")
            
            for i, result in enumerate(results, 1):
                logger.info(f"  {i}. {result['chunk_id']} (similarity: {result['similarity_score']:.3f})")
                logger.info(f"     {result['chunk_text'][:100]}...")
            
            return True
            
    except Exception as e:
        logger.error(f"Error testing similarity search: {e}")
        return False

def main():
    """Main function"""
    
    print("=== SAP iFlow Embeddings - Supabase Upload ===")
    
    # Check for embeddings file
    embeddings_file = "sap_iflow_embeddings_output.tsv"
    
    if not os.path.exists(embeddings_file):
        print(f"ERROR: Embeddings file not found: {embeddings_file}")
        print("Please run the embedding generation first.")
        return
    
    # Connect to database
    connection = connect_to_database()
    if not connection:
        print("ERROR: Could not connect to database.")
        return
    
    try:
        # Setup database
        if not setup_database(connection):
            print("ERROR: Could not setup vector database.")
            return
        
        # Load embeddings
        embeddings_data = load_embeddings_from_file(embeddings_file)
        
        if not embeddings_data:
            print("ERROR: No valid embeddings found in file.")
            return
        
        # Upload embeddings
        if not upload_embeddings(connection, embeddings_data):
            print("ERROR: Failed to upload embeddings.")
            return
        
        # Test similarity search
        test_similarity_search(connection)
        
        print("\nSUCCESS: SAP iFlow embeddings successfully uploaded to Supabase!")
        print("\nNext steps:")
        print("1. Test similarity search in your Supabase dashboard")
        print("2. Build RAG applications using the embedded data")
        print("3. Create semantic search interfaces")
        
    finally:
        if connection:
            connection.close()
            logger.info("Database connection closed")

if __name__ == "__main__":
    main()
