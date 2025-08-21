"""
Check Supabase connection and table status from VS Code
"""

import os
import psycopg2
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def check_connection_and_tables():
    """Check if we can connect to Supabase and see tables"""
    
    print("=== Checking Supabase Connection from VS Code ===")
    
    # Get database credentials
    db_host = os.getenv('DB_HOST')
    db_port = int(os.getenv('DB_PORT', 5432))
    db_name = os.getenv('DB_NAME', 'postgres')
    db_user = os.getenv('DB_USER', 'postgres')
    db_password = os.getenv('DB_PASSWORD')
    
    print(f"Host: {db_host}")
    print(f"Port: {db_port}")
    print(f"Database: {db_name}")
    print(f"User: {db_user}")
    print(f"Password: {'*' * len(db_password) if db_password else 'NOT SET'}")
    
    if not db_password or db_password.startswith('your_'):
        print("ERROR: Database password not properly set in .env file")
        return False
    
    try:
        # Try to connect
        print("\nAttempting connection...")
        connection = psycopg2.connect(
            host=db_host,
            port=db_port,
            database=db_name,
            user=db_user,
            password=db_password,
            connect_timeout=10
        )
        
        print("SUCCESS: Connected to Supabase!")
        
        # Check if pgvector extension exists
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector';")
            vector_exists = cursor.fetchone() is not None
            print(f"pgvector extension: {'Available' if vector_exists else 'NOT AVAILABLE'}")
            
            # List all tables
            cursor.execute("""
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public' 
                ORDER BY table_name;
            """)
            tables = cursor.fetchall()
            
            print(f"\nTables in database ({len(tables)} found):")
            for table in tables:
                print(f"  - {table[0]}")
            
            # Check specifically for our table
            cursor.execute("""
                SELECT table_name 
                FROM information_schema.tables 
                WHERE table_schema = 'public' 
                AND table_name = 'sap_iflow_embeddings';
            """)
            our_table = cursor.fetchone()
            
            if our_table:
                print(f"\n✅ Table 'sap_iflow_embeddings' EXISTS")
                
                # Check table structure
                cursor.execute("""
                    SELECT column_name, data_type, is_nullable
                    FROM information_schema.columns 
                    WHERE table_name = 'sap_iflow_embeddings'
                    ORDER BY ordinal_position;
                """)
                columns = cursor.fetchall()
                
                print("Table structure:")
                for col in columns:
                    print(f"  - {col[0]}: {col[1]} ({'NULL' if col[2] == 'YES' else 'NOT NULL'})")
                
                # Check row count
                cursor.execute("SELECT COUNT(*) FROM sap_iflow_embeddings;")
                row_count = cursor.fetchone()[0]
                print(f"\nRows in table: {row_count}")
                
            else:
                print(f"\n❌ Table 'sap_iflow_embeddings' DOES NOT EXIST")
                print("You need to create the table first!")
        
        connection.close()
        return True
        
    except Exception as e:
        print(f"ERROR: Connection failed: {e}")
        return False

def show_create_table_sql():
    """Show the SQL to create the table"""
    
    print("\n=== SQL to Create Table ===")
    print("""
-- First enable vector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create the table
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

-- Create indexes
CREATE INDEX IF NOT EXISTS idx_sap_iflow_chunk_id ON sap_iflow_embeddings (chunk_id);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_component_type ON sap_iflow_embeddings (component_type);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_embedding_cosine 
ON sap_iflow_embeddings 
USING ivfflat (embedding vector_cosine_ops) 
WITH (lists = 100);
""")

if __name__ == "__main__":
    success = check_connection_and_tables()
    
    if not success:
        print("\n=== Troubleshooting ===")
        print("1. Check your .env file has correct Supabase credentials")
        print("2. Make sure your internet connection is working")
        print("3. Try connecting through Supabase dashboard directly")
    
    show_create_table_sql()
