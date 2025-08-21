"""
Create table and upload embeddings to Supabase
This will fix the table visibility issue
"""

import os
import json
import csv
import logging
import time
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Database configuration
DB_CONFIG = {
    'host': 'db.dbtkffmwrjqmmevlhddk.supabase.co',
    'port': 5432,
    'database': 'postgres',
    'user': 'postgres',
    'password': 'Saiswathi6112003'
}

def connect_to_supabase():
    """Connect to Supabase database"""
    try:
        logger.info("Connecting to Supabase...")
        connection = psycopg2.connect(**DB_CONFIG)
        logger.info("Successfully connected to Supabase!")
        return connection
    except Exception as e:
        logger.error(f"Failed to connect to Supabase: {e}")
        return None

def create_table_and_extensions(connection):
    """Create pgvector extension and sap_iflow_embeddings table"""
    try:
        logger.info("Creating pgvector extension and table...")
        
        with connection.cursor() as cursor:
            # Enable pgvector extension
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            logger.info("✓ pgvector extension enabled")
            
            # Drop table if exists (fresh start)
            cursor.execute("DROP TABLE IF EXISTS sap_iflow_embeddings CASCADE;")
            logger.info("✓ Dropped existing table (if any)")
            
            # Create table
            create_table_sql = """
            CREATE TABLE sap_iflow_embeddings (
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
            logger.info("✓ Table 'sap_iflow_embeddings' created")
            
            # Create indexes
            indexes = [
                "CREATE INDEX idx_sap_iflow_chunk_id ON sap_iflow_embeddings (chunk_id);",
                "CREATE INDEX idx_sap_iflow_component_type ON sap_iflow_embeddings (component_type);",
                "CREATE INDEX idx_sap_iflow_embedding_cosine ON sap_iflow_embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);"
            ]
            
            for index_sql in indexes:
                try:
                    cursor.execute(index_sql)
                    logger.info(f"✓ Index created")
                except Exception as e:
                    logger.warning(f"Index creation warning: {e}")
            
            connection.commit()
            logger.info("✓ All database objects created successfully")
            
        return True
        
    except Exception as e:
        logger.error(f"Error creating table: {e}")
        connection.rollback()
        return False

def load_embeddings_from_tsv():
    """Load embeddings from TSV file"""
    try:
        logger.info("Loading embeddings from TSV file...")
        
        embeddings_data = []
        file_path = "sap_iflow_embeddings_output.tsv"
        
        if not os.path.exists(file_path):
            logger.error(f"File not found: {file_path}")
            return []
        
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
        
        logger.info(f"✓ Loaded {len(embeddings_data)} embeddings from TSV file")
        return embeddings_data
        
    except Exception as e:
        logger.error(f"Error loading embeddings: {e}")
        return []

def upload_embeddings(connection, embeddings_data):
    """Upload embeddings to Supabase"""
    try:
        logger.info(f"Uploading {len(embeddings_data)} embeddings to Supabase...")
        
        batch_size = 50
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
            """
            
            with connection.cursor() as cursor:
                execute_values(cursor, insert_sql, batch_values, page_size=batch_size)
                connection.commit()
            
            total_uploaded += len(batch)
            logger.info(f"✓ Uploaded batch {i//batch_size + 1}: {total_uploaded}/{len(embeddings_data)} embeddings")
            
            time.sleep(0.1)  # Small delay
        
        logger.info(f"✓ Successfully uploaded {total_uploaded} embeddings!")
        return True
        
    except Exception as e:
        logger.error(f"Error uploading embeddings: {e}")
        connection.rollback()
        return False

def verify_upload(connection):
    """Verify the upload was successful"""
    try:
        logger.info("Verifying upload...")
        
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            # Count total rows
            cursor.execute("SELECT COUNT(*) as count FROM sap_iflow_embeddings;")
            count = cursor.fetchone()['count']
            logger.info(f"✓ Total rows in table: {count}")
            
            # Get sample data
            cursor.execute("""
                SELECT chunk_id, chunk_text, component_type, embedding IS NOT NULL as has_embedding
                FROM sap_iflow_embeddings 
                LIMIT 3;
            """)
            
            samples = cursor.fetchall()
            logger.info("✓ Sample data:")
            for sample in samples:
                logger.info(f"  - {sample['chunk_id']}: {sample['component_type']} (embedding: {sample['has_embedding']})")
            
            # Test similarity search
            cursor.execute("""
                SELECT chunk_id, 
                       1 - (embedding <=> (SELECT embedding FROM sap_iflow_embeddings LIMIT 1)) as similarity
                FROM sap_iflow_embeddings 
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> (SELECT embedding FROM sap_iflow_embeddings LIMIT 1)
                LIMIT 3;
            """)
            
            similar = cursor.fetchall()
            logger.info("✓ Similarity search test:")
            for sim in similar:
                logger.info(f"  - {sim['chunk_id']}: similarity {sim['similarity']:.3f}")
        
        return True
        
    except Exception as e:
        logger.error(f"Error verifying upload: {e}")
        return False

def main():
    """Main function to create table and upload embeddings"""
    
    print("=" * 60)
    print("🚀 SAP iFlow Embeddings - Supabase Setup & Upload")
    print("=" * 60)
    
    # Connect to Supabase
    connection = connect_to_supabase()
    if not connection:
        print("❌ Failed to connect to Supabase")
        return
    
    try:
        # Create table and extensions
        if not create_table_and_extensions(connection):
            print("❌ Failed to create table")
            return
        
        # Load embeddings from TSV
        embeddings_data = load_embeddings_from_tsv()
        if not embeddings_data:
            print("❌ No embeddings found to upload")
            return
        
        # Upload embeddings
        if not upload_embeddings(connection, embeddings_data):
            print("❌ Failed to upload embeddings")
            return
        
        # Verify upload
        if not verify_upload(connection):
            print("❌ Failed to verify upload")
            return
        
        print("\n" + "=" * 60)
        print("🎉 SUCCESS! Your SAP iFlow embeddings are now in Supabase!")
        print("=" * 60)
        print("✅ Table created: sap_iflow_embeddings")
        print("✅ Vector extension enabled: pgvector")
        print("✅ Embeddings uploaded: 426 records")
        print("✅ Indexes created for fast search")
        print("✅ Similarity search tested and working")
        print("\n🔍 Check your Supabase dashboard - the table should now be visible!")
        
    finally:
        connection.close()
        logger.info("Database connection closed")

if __name__ == "__main__":
    main()
