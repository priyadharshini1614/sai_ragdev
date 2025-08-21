"""
Upload embeddings via Supabase REST API
Alternative method that bypasses PostgreSQL connection issues
"""

import json
import csv
import requests
import time
from typing import List, Dict, Any

# Supabase configuration
SUPABASE_URL = "https://dbtkffmwrjqmmevlhddk.supabase.co"
SUPABASE_ANON_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImRidGtmZm13cmpxbW1ldmxoZGRrIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NTU2OTIxNjksImV4cCI6MjA3MTI2ODE2OX0.IgMMuR6Ri9ECHXHb6qAN3lrgdy5jkDQm49qXCccGEW4"
SUPABASE_SERVICE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImRidGtmZm13cmpxbW1ldmxoZGRrIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTc1NTY5MjE2OSwiZXhwIjoyMDcxMjY4MTY5fQ.MWljK5mWGq4uJvwz1qqNp5kLdRmDFuwsUphvT4lezbs"

class SupabaseRESTUploader:
    """Upload embeddings using Supabase REST API"""
    
    def __init__(self):
        self.base_url = SUPABASE_URL
        self.headers = {
            "apikey": SUPABASE_SERVICE_KEY,
            "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
            "Content-Type": "application/json",
            "Prefer": "return=minimal"
        }
    
    def test_connection(self):
        """Test REST API connection"""
        try:
            response = requests.get(f"{self.base_url}/rest/v1/", headers=self.headers, timeout=10)
            if response.status_code == 200:
                print("SUCCESS: REST API connection working")
                return True
            else:
                print(f"ERROR: REST API returned {response.status_code}")
                return False
        except Exception as e:
            print(f"ERROR: REST API connection failed: {e}")
            return False
    
    def create_table_via_sql(self):
        """Create table using SQL RPC"""
        try:
            sql_query = """
            CREATE EXTENSION IF NOT EXISTS vector;
            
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
            
            CREATE INDEX IF NOT EXISTS idx_sap_iflow_chunk_id ON sap_iflow_embeddings (chunk_id);
            CREATE INDEX IF NOT EXISTS idx_sap_iflow_component_type ON sap_iflow_embeddings (component_type);
            CREATE INDEX IF NOT EXISTS idx_sap_iflow_embedding_cosine ON sap_iflow_embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
            """
            
            # Use SQL RPC endpoint
            response = requests.post(
                f"{self.base_url}/rest/v1/rpc/exec_sql",
                headers=self.headers,
                json={"sql": sql_query},
                timeout=30
            )
            
            if response.status_code in [200, 201, 204]:
                print("SUCCESS: Table created via REST API")
                return True
            else:
                print(f"ERROR: Table creation failed: {response.status_code} - {response.text}")
                return False
                
        except Exception as e:
            print(f"ERROR: Table creation failed: {e}")
            return False
    
    def load_embeddings_from_file(self, file_path="sap_iflow_embeddings_output.tsv"):
        """Load embeddings from TSV file"""
        
        embeddings_data = []
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f, delimiter='\t')
                
                for row in reader:
                    # Parse embedding vector
                    embedding_str = row.get('embedding_vector', '[]')
                    try:
                        embedding = json.loads(embedding_str)
                        if len(embedding) != 1536:
                            continue
                    except:
                        continue
                    
                    # Prepare data for REST API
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
            
            print(f"Loaded {len(embeddings_data)} embeddings from file")
            return embeddings_data
            
        except Exception as e:
            print(f"ERROR: Failed to load embeddings: {e}")
            return []
    
    def upload_embeddings_batch(self, embeddings_batch):
        """Upload a batch of embeddings via REST API"""
        
        try:
            response = requests.post(
                f"{self.base_url}/rest/v1/sap_iflow_embeddings",
                headers=self.headers,
                json=embeddings_batch,
                timeout=60
            )
            
            if response.status_code in [200, 201, 204]:
                return True
            else:
                print(f"ERROR: Batch upload failed: {response.status_code} - {response.text}")
                return False
                
        except Exception as e:
            print(f"ERROR: Batch upload exception: {e}")
            return False
    
    def upload_all_embeddings(self, embeddings_data, batch_size=10):
        """Upload all embeddings in batches"""
        
        total_uploaded = 0
        total_failed = 0
        
        for i in range(0, len(embeddings_data), batch_size):
            batch = embeddings_data[i:i + batch_size]
            
            print(f"Uploading batch {i//batch_size + 1}: {i+1}-{min(i+batch_size, len(embeddings_data))}/{len(embeddings_data)}")
            
            if self.upload_embeddings_batch(batch):
                total_uploaded += len(batch)
                print(f"  SUCCESS: Uploaded {len(batch)} embeddings")
            else:
                total_failed += len(batch)
                print(f"  FAILED: Could not upload {len(batch)} embeddings")
            
            # Rate limiting
            time.sleep(1)
        
        print(f"\n=== Upload Complete ===")
        print(f"Total uploaded: {total_uploaded}")
        print(f"Total failed: {total_failed}")
        
        return total_uploaded > 0
    
    def test_uploaded_data(self):
        """Test that data was uploaded correctly"""
        
        try:
            response = requests.get(
                f"{self.base_url}/rest/v1/sap_iflow_embeddings?select=chunk_id,chunk_text&limit=3",
                headers=self.headers,
                timeout=10
            )
            
            if response.status_code == 200:
                data = response.json()
                print(f"\nSUCCESS: Found {len(data)} sample records:")
                for record in data:
                    print(f"  {record['chunk_id']}: {record['chunk_text'][:50]}...")
                return True
            else:
                print(f"ERROR: Could not verify data: {response.status_code}")
                return False
                
        except Exception as e:
            print(f"ERROR: Verification failed: {e}")
            return False

def main():
    """Main upload function"""
    
    print("=== Supabase REST API Upload ===")
    
    uploader = SupabaseRESTUploader()
    
    # Test connection
    if not uploader.test_connection():
        print("ERROR: Cannot connect to Supabase REST API")
        return
    
    # Create table
    if not uploader.create_table_via_sql():
        print("ERROR: Cannot create table")
        return
    
    # Load embeddings
    embeddings_data = uploader.load_embeddings_from_file()
    if not embeddings_data:
        print("ERROR: No embeddings to upload")
        return
    
    # Upload embeddings
    if uploader.upload_all_embeddings(embeddings_data):
        print("SUCCESS: Embeddings uploaded!")
        uploader.test_uploaded_data()
    else:
        print("ERROR: Upload failed")

if __name__ == "__main__":
    main()
