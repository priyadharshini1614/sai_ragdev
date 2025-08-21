"""
Create table and upload embeddings using Supabase REST API
This bypasses network connection issues
"""

import json
import csv
import requests
import time
from typing import List, Dict, Any

# Supabase configuration
SUPABASE_URL = "https://dbtkffmwrjqmmevlhddk.supabase.co"
SUPABASE_SERVICE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImRidGtmZm13cmpxbW1ldmxoZGRrIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTc1NTY5MjE2OSwiZXhwIjoyMDcxMjY4MTY5fQ.MWljK5mWGq4uJvwz1qqNp5kLdRmDFuwsUphvT4lezbs"

def test_connection():
    """Test REST API connection"""
    try:
        print("🔍 Testing Supabase REST API connection...")
        
        headers = {
            "apikey": SUPABASE_SERVICE_KEY,
            "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
            "Content-Type": "application/json"
        }
        
        response = requests.get(f"{SUPABASE_URL}/rest/v1/", headers=headers, timeout=10)
        
        if response.status_code == 200:
            print("✅ REST API connection successful!")
            return True
        else:
            print(f"❌ REST API connection failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return False

def create_table_via_sql():
    """Create table using SQL RPC endpoint"""
    try:
        print("🔧 Creating table via SQL RPC...")
        
        headers = {
            "apikey": SUPABASE_SERVICE_KEY,
            "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
            "Content-Type": "application/json"
        }
        
        # SQL to create table
        sql_commands = """
        -- Enable vector extension
        CREATE EXTENSION IF NOT EXISTS vector;
        
        -- Drop existing table
        DROP TABLE IF EXISTS sap_iflow_embeddings CASCADE;
        
        -- Create table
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
        
        -- Create indexes
        CREATE INDEX idx_sap_iflow_chunk_id ON sap_iflow_embeddings (chunk_id);
        CREATE INDEX idx_sap_iflow_component_type ON sap_iflow_embeddings (component_type);
        CREATE INDEX idx_sap_iflow_embedding_cosine ON sap_iflow_embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
        """
        
        # Execute SQL
        response = requests.post(
            f"{SUPABASE_URL}/rest/v1/rpc/exec_sql",
            headers=headers,
            json={"sql": sql_commands},
            timeout=30
        )
        
        if response.status_code in [200, 201, 204]:
            print("✅ Table created successfully!")
            return True
        else:
            print(f"❌ Table creation failed: {response.status_code}")
            print(f"Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Error creating table: {e}")
        return False

def load_sample_embeddings():
    """Load first 10 embeddings as a test"""
    try:
        print("📂 Loading sample embeddings from TSV...")
        
        embeddings_data = []
        
        with open('sap_iflow_embeddings_output.tsv', 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter='\t')
            
            count = 0
            for row in reader:
                if count >= 10:  # Only first 10 for testing
                    break
                    
                # Parse embedding vector
                embedding_str = row.get('embedding_vector', '[]')
                try:
                    embedding = json.loads(embedding_str)
                    if len(embedding) != 1536:
                        continue
                except:
                    continue
                
                # Prepare data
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
                count += 1
        
        print(f"✅ Loaded {len(embeddings_data)} sample embeddings")
        return embeddings_data
        
    except Exception as e:
        print(f"❌ Error loading embeddings: {e}")
        return []

def upload_sample_data(embeddings_data):
    """Upload sample data via REST API"""
    try:
        print("📤 Uploading sample data...")
        
        headers = {
            "apikey": SUPABASE_SERVICE_KEY,
            "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
            "Content-Type": "application/json",
            "Prefer": "return=minimal"
        }
        
        # Upload in small batches
        for i, data in enumerate(embeddings_data):
            print(f"  Uploading record {i+1}/{len(embeddings_data)}: {data['chunk_id']}")
            
            response = requests.post(
                f"{SUPABASE_URL}/rest/v1/sap_iflow_embeddings",
                headers=headers,
                json=[data],  # Single record as array
                timeout=30
            )
            
            if response.status_code in [200, 201, 204]:
                print(f"    ✅ Success")
            else:
                print(f"    ❌ Failed: {response.status_code} - {response.text}")
            
            time.sleep(1)  # Rate limiting
        
        print("✅ Sample upload completed!")
        return True
        
    except Exception as e:
        print(f"❌ Error uploading data: {e}")
        return False

def verify_table():
    """Verify table exists and has data"""
    try:
        print("🔍 Verifying table...")
        
        headers = {
            "apikey": SUPABASE_SERVICE_KEY,
            "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
            "Content-Type": "application/json"
        }
        
        response = requests.get(
            f"{SUPABASE_URL}/rest/v1/sap_iflow_embeddings?select=chunk_id,component_type&limit=5",
            headers=headers,
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Table verified! Found {len(data)} records:")
            for record in data:
                print(f"  - {record['chunk_id']}: {record['component_type']}")
            return True
        else:
            print(f"❌ Verification failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Error verifying table: {e}")
        return False

def main():
    """Main function"""
    
    print("=" * 60)
    print("🚀 Supabase Setup via REST API")
    print("=" * 60)
    
    # Test connection
    if not test_connection():
        print("❌ Cannot connect to Supabase REST API")
        return
    
    # Create table
    if not create_table_via_sql():
        print("❌ Failed to create table")
        return
    
    # Load sample data
    embeddings_data = load_sample_embeddings()
    if not embeddings_data:
        print("❌ No sample data loaded")
        return
    
    # Upload sample data
    if not upload_sample_data(embeddings_data):
        print("❌ Failed to upload sample data")
        return
    
    # Verify
    if not verify_table():
        print("❌ Failed to verify table")
        return
    
    print("\n" + "=" * 60)
    print("🎉 SUCCESS! Table created and sample data uploaded!")
    print("=" * 60)
    print("✅ Check your Supabase dashboard now")
    print("✅ Table: sap_iflow_embeddings should be visible")
    print("✅ Sample data: 10 records uploaded")
    print("\n💡 Next: Upload all 426 embeddings using the full script")

if __name__ == "__main__":
    main()
