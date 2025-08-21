"""
Example usage of SAP iFlow Embeddings Pipeline
"""
from sap_iflow_embeddings_pipeline import SAP_iFlow_EmbeddingPipeline
import os

def example_basic_usage():
    """Basic usage example"""
    
    # Configuration
    TSV_FILE_PATH = "sap_iflow_chunks.tsv"
    
    SUPABASE_CONFIG = {
        'host': 'db.dbtkffmwrjqmmevlhddk.supabase.co',
        'port': 5432,
        'database': 'postgres',
        'user': 'postgres',
        'password': 'Saiswathi6112003'
    }
    
    # Initialize pipeline
    pipeline = SAP_iFlow_EmbeddingPipeline(TSV_FILE_PATH, SUPABASE_CONFIG)
    
    # Run with UnixCoder (recommended for SAP iFlow)
    success = pipeline.run_pipeline('unixcoder')
    
    if success:
        print("✅ Pipeline completed successfully!")
    else:
        print("❌ Pipeline failed!")

def example_custom_model():
    """Example with custom model selection"""
    
    TSV_FILE_PATH = "sap_iflow_chunks.tsv"
    
    SUPABASE_CONFIG = {
        'host': os.getenv('DB_HOST'),
        'port': int(os.getenv('DB_PORT', 5432)),
        'database': os.getenv('DB_NAME'),
        'user': os.getenv('DB_USER'),
        'password': os.getenv('DB_PASSWORD')
    }
    
    pipeline = SAP_iFlow_EmbeddingPipeline(TSV_FILE_PATH, SUPABASE_CONFIG)
    
    # Try different models
    models_to_try = ['minilm', 'mpnet', 'unixcoder']
    
    for model in models_to_try:
        print(f"\n🤖 Testing model: {model}")
        table_name = f"sap_iflow_embeddings_{model}"
        
        try:
            success = pipeline.run_pipeline(model, table_name)
            if success:
                print(f"✅ {model} completed successfully!")
            else:
                print(f"❌ {model} failed!")
        except Exception as e:
            print(f"❌ {model} error: {e}")

def example_similarity_search():
    """Example of how to perform similarity search after embeddings are created"""
    
    import psycopg2
    from psycopg2.extras import RealDictCursor
    
    # Connect to database
    conn = psycopg2.connect(
        host='db.dbtkffmwrjqmmevlhddk.supabase.co',
        port=5432,
        database='postgres',
        user='postgres',
        password='Saiswathi6112003'
    )
    
    # Example similarity search
    with conn.cursor(cursor_factory=RealDictCursor) as cursor:
        # Search for similar Groovy scripts
        cursor.execute("""
            SELECT 
                chunk_id,
                chunk_text,
                component_type,
                1 - (embedding <=> (
                    SELECT embedding FROM sap_iflow_embeddings 
                    WHERE component_type = 'groovy_script' 
                    LIMIT 1
                )::vector) as similarity_score
            FROM sap_iflow_embeddings
            WHERE component_type = 'groovy_script'
            ORDER BY embedding <=> (
                SELECT embedding FROM sap_iflow_embeddings 
                WHERE component_type = 'groovy_script' 
                LIMIT 1
            )::vector
            LIMIT 5
        """)
        
        results = cursor.fetchall()
        
        print("🔍 Similar Groovy Scripts:")
        for result in results:
            print(f"  {result['chunk_id']} (similarity: {result['similarity_score']:.3f})")
            print(f"  {result['chunk_text'][:100]}...")
            print()
    
    conn.close()

if __name__ == "__main__":
    # Run basic example
    example_basic_usage()
    
    # Uncomment to try other examples
    # example_custom_model()
    # example_similarity_search()
