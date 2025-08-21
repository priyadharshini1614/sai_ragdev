"""
Add OpenAI embeddings to existing Supabase table
Run this after uploading your TSV data to Supabase
"""
import json
import time
import urllib.request
import urllib.parse
import psycopg2
from psycopg2.extras import RealDictCursor

# Configuration - Update these with your credentials
OPENAI_API_KEY = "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"

# Supabase Database Configuration
DB_CONFIG = {
    'host': 'db.dbtkffmwrjqmmevlhddk.supabase.co',
    'port': 5432,
    'database': 'postgres',
    'user': 'postgres',
    'password': 'Saiswathi6112003'
}

def get_openai_embedding(text, api_key):
    """Get embedding from OpenAI API using urllib"""
    
    url = "https://api.openai.com/v1/embeddings"
    
    data = {
        "input": text,
        "model": "text-embedding-ada-002"
    }
    
    json_data = json.dumps(data).encode('utf-8')
    
    req = urllib.request.Request(url, data=json_data)
    req.add_header('Authorization', f'Bearer {api_key}')
    req.add_header('Content-Type', 'application/json')
    
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result["data"][0]["embedding"]
    except Exception as e:
        print(f"Error getting embedding: {e}")
        return None

def connect_to_supabase():
    """Connect to Supabase PostgreSQL database"""
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        print("✓ Connected to Supabase database")
        return conn
    except Exception as e:
        print(f"❌ Error connecting to database: {e}")
        return None

def add_embedding_column(conn):
    """Add embedding column to existing table"""
    try:
        with conn.cursor() as cursor:
            # Enable pgvector extension
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            
            # Add embedding column
            cursor.execute("""
                ALTER TABLE sap_iflow_chunks 
                ADD COLUMN IF NOT EXISTS embedding VECTOR(1536);
            """)
            
            conn.commit()
            print("✓ Added embedding column to table")
            
    except Exception as e:
        print(f"❌ Error adding embedding column: {e}")
        conn.rollback()

def create_vector_index(conn):
    """Create vector index for fast similarity search"""
    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                CREATE INDEX IF NOT EXISTS idx_sap_iflow_embedding_cosine 
                ON sap_iflow_chunks 
                USING ivfflat (embedding vector_cosine_ops) 
                WITH (lists = 100);
            """)
            
            conn.commit()
            print("✓ Created vector index")
            
    except Exception as e:
        print(f"❌ Error creating vector index: {e}")
        conn.rollback()

def get_chunks_without_embeddings(conn, limit=None):
    """Get chunks that don't have embeddings yet"""
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            query = """
                SELECT chunk_id, chunk_text 
                FROM sap_iflow_chunks 
                WHERE embedding IS NULL
                ORDER BY chunk_id
            """
            
            if limit:
                query += f" LIMIT {limit}"
            
            cursor.execute(query)
            chunks = cursor.fetchall()
            
            print(f"✓ Found {len(chunks)} chunks without embeddings")
            return chunks
            
    except Exception as e:
        print(f"❌ Error getting chunks: {e}")
        return []

def update_chunk_embedding(conn, chunk_id, embedding):
    """Update a single chunk with its embedding"""
    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                UPDATE sap_iflow_chunks 
                SET embedding = %s 
                WHERE chunk_id = %s
            """, (embedding, chunk_id))
            
            conn.commit()
            return True
            
    except Exception as e:
        print(f"❌ Error updating chunk {chunk_id}: {e}")
        conn.rollback()
        return False

def process_embeddings(conn, api_key, batch_size=10, max_chunks=None):
    """Process chunks and add embeddings"""
    
    # Get chunks without embeddings
    chunks = get_chunks_without_embeddings(conn, max_chunks)
    
    if not chunks:
        print("✓ All chunks already have embeddings!")
        return
    
    print(f"🤖 Processing {len(chunks)} chunks...")
    print(f"⏱️  Estimated time: {len(chunks)} seconds (1 sec per chunk for rate limiting)")
    print(f"💰 Estimated cost: ${len(chunks) * 0.0001:.4f} USD")
    
    successful = 0
    failed = 0
    
    for i, chunk in enumerate(chunks):
        chunk_id = chunk['chunk_id']
        chunk_text = chunk['chunk_text']
        
        print(f"Processing {i+1}/{len(chunks)}: {chunk_id}")
        
        # Get embedding
        embedding = get_openai_embedding(chunk_text, api_key)
        
        if embedding:
            # Update database
            if update_chunk_embedding(conn, chunk_id, embedding):
                successful += 1
                print(f"  ✓ Updated {chunk_id}")
            else:
                failed += 1
                print(f"  ❌ Failed to update {chunk_id}")
        else:
            failed += 1
            print(f"  ❌ Failed to get embedding for {chunk_id}")
        
        # Rate limiting
        time.sleep(1)
        
        # Progress update
        if (i + 1) % batch_size == 0:
            print(f"Progress: {i+1}/{len(chunks)} completed")
    
    print(f"\n=== Processing Complete ===")
    print(f"Successful: {successful}")
    print(f"Failed: {failed}")
    print(f"Total processed: {successful + failed}")

def test_similarity_search(conn):
    """Test similarity search functionality"""
    try:
        # Get a sample embedding
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("""
                SELECT chunk_id, chunk_text, embedding 
                FROM sap_iflow_chunks 
                WHERE embedding IS NOT NULL 
                LIMIT 1
            """)
            
            sample = cursor.fetchone()
            
            if not sample:
                print("❌ No embeddings found for testing")
                return
            
            # Test similarity search
            cursor.execute("""
                SELECT 
                    chunk_id,
                    chunk_text,
                    1 - (embedding <=> %s::vector) as similarity_score
                FROM sap_iflow_chunks 
                WHERE embedding IS NOT NULL
                ORDER BY embedding <=> %s::vector
                LIMIT 5
            """, (sample['embedding'], sample['embedding']))
            
            results = cursor.fetchall()
            
            print(f"\n=== Similarity Search Test ===")
            print(f"Query chunk: {sample['chunk_id']}")
            print(f"Results:")
            
            for i, result in enumerate(results, 1):
                print(f"{i}. {result['chunk_id']} (similarity: {result['similarity_score']:.3f})")
                print(f"   {result['chunk_text'][:100]}...")
            
    except Exception as e:
        print(f"❌ Error testing similarity search: {e}")

def get_embedding_stats(conn):
    """Get statistics about embeddings"""
    try:
        with conn.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("""
                SELECT 
                    COUNT(*) as total_chunks,
                    COUNT(embedding) as chunks_with_embeddings,
                    COUNT(*) - COUNT(embedding) as chunks_without_embeddings
                FROM sap_iflow_chunks
            """)
            
            stats = cursor.fetchone()
            
            print(f"\n=== Embedding Statistics ===")
            print(f"Total chunks: {stats['total_chunks']}")
            print(f"With embeddings: {stats['chunks_with_embeddings']}")
            print(f"Without embeddings: {stats['chunks_without_embeddings']}")
            
            if stats['chunks_with_embeddings'] > 0:
                completion_rate = (stats['chunks_with_embeddings'] / stats['total_chunks']) * 100
                print(f"Completion rate: {completion_rate:.1f}%")
            
    except Exception as e:
        print(f"❌ Error getting stats: {e}")

def main():
    """Main function"""
    print("=== SAP iFlow Embeddings - Add to Supabase ===\n")
    
    # Check API key
    if not OPENAI_API_KEY or OPENAI_API_KEY == "your_openai_key":
        print("❌ Please set your OpenAI API key in the script!")
        return
    
    # Connect to database
    conn = connect_to_supabase()
    if not conn:
        return
    
    try:
        # Add embedding column if it doesn't exist
        add_embedding_column(conn)
        
        # Get current stats
        get_embedding_stats(conn)
        
        # Ask user what to do
        print("\nOptions:")
        print("1. Process all chunks without embeddings")
        print("2. Process first 10 chunks (for testing)")
        print("3. Process first 50 chunks")
        print("4. Just create vector index")
        print("5. Test similarity search")
        print("6. Show statistics only")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == "1":
            process_embeddings(conn, OPENAI_API_KEY)
            create_vector_index(conn)
            test_similarity_search(conn)
            
        elif choice == "2":
            process_embeddings(conn, OPENAI_API_KEY, max_chunks=10)
            create_vector_index(conn)
            test_similarity_search(conn)
            
        elif choice == "3":
            process_embeddings(conn, OPENAI_API_KEY, max_chunks=50)
            create_vector_index(conn)
            test_similarity_search(conn)
            
        elif choice == "4":
            create_vector_index(conn)
            
        elif choice == "5":
            test_similarity_search(conn)
            
        elif choice == "6":
            get_embedding_stats(conn)
            
        else:
            print("Invalid choice")
        
    finally:
        conn.close()
        print("\n✓ Database connection closed")

if __name__ == "__main__":
    main()
