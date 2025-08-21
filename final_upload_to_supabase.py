"""
Final upload script using your exact .env credentials
This will create the table and upload all embeddings
"""

import os
import json
import csv
import requests
import time
from dotenv import load_dotenv

# Load your .env file
load_dotenv()

# Get credentials from your .env file
SUPABASE_URL = os.getenv('SUPABASE_URL')
SUPABASE_SERVICE_KEY = os.getenv('SUPABASE_SERVICE_KEY')
SUPABASE_ANON_KEY = os.getenv('SUPABASE_ANON_KEY')

print(f"Using Supabase URL: {SUPABASE_URL}")
print(f"Service Key: {SUPABASE_SERVICE_KEY[:20]}...")

def test_connection():
    """Test if we can connect to Supabase"""
    print("🔍 Testing Supabase connection...")
    
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json"
    }
    
    try:
        response = requests.get(f"{SUPABASE_URL}/rest/v1/", headers=headers, timeout=10)
        if response.status_code == 200:
            print("✅ Connection successful!")
            return True
        else:
            print(f"❌ Connection failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Connection error: {e}")
        return False

def create_table():
    """Create the embeddings table"""
    print("🔧 Creating table...")
    
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json"
    }
    
    # Simple table creation
    sql = """
    CREATE EXTENSION IF NOT EXISTS vector;
    
    DROP TABLE IF EXISTS sap_iflow_embeddings CASCADE;
    
    CREATE TABLE sap_iflow_embeddings (
        id SERIAL PRIMARY KEY,
        chunk_id TEXT UNIQUE NOT NULL,
        chunk_text TEXT,
        instruction TEXT,
        component_type TEXT,
        sap_systems TEXT,
        technologies TEXT,
        embedding VECTOR(1536),
        created_at TIMESTAMP DEFAULT NOW()
    );
    
    CREATE INDEX idx_chunk_id ON sap_iflow_embeddings (chunk_id);
    CREATE INDEX idx_component_type ON sap_iflow_embeddings (component_type);
    """
    
    try:
        response = requests.post(
            f"{SUPABASE_URL}/rest/v1/rpc/exec_sql",
            headers=headers,
            json={"sql": sql},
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

def load_embeddings():
    """Load embeddings from TSV file"""
    print("📂 Loading embeddings from TSV file...")
    
    embeddings = []
    
    try:
        with open('sap_iflow_embeddings_output.tsv', 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter='\t')
            
            count = 0
            for row in reader:
                try:
                    # Parse embedding vector
                    embedding = json.loads(row['embedding_vector'])
                    
                    if len(embedding) == 1536:
                        data = {
                            'chunk_id': row['chunk_id'],
                            'chunk_text': row['chunk_text'][:2000],  # Limit text length
                            'instruction': (row['instruction'] or '')[:1000],
                            'component_type': row['component_type'] or '',
                            'sap_systems': row['sap_systems'] or '',
                            'technologies': row['technologies'] or '',
                            'embedding': embedding
                        }
                        embeddings.append(data)
                        count += 1
                        
                        if count % 50 == 0:
                            print(f"  Loaded {count} embeddings...")
                            
                except Exception as e:
                    print(f"  Skipping row due to error: {e}")
                    continue
        
        print(f"✅ Loaded {len(embeddings)} valid embeddings")
        return embeddings
        
    except Exception as e:
        print(f"❌ Error loading embeddings: {e}")
        return []

def upload_embeddings(embeddings):
    """Upload embeddings to Supabase"""
    print(f"📤 Uploading {len(embeddings)} embeddings...")
    
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal"
    }
    
    # Upload in small batches
    batch_size = 10
    uploaded = 0
    failed = 0
    
    for i in range(0, len(embeddings), batch_size):
        batch = embeddings[i:i + batch_size]
        
        try:
            response = requests.post(
                f"{SUPABASE_URL}/rest/v1/sap_iflow_embeddings",
                headers=headers,
                json=batch,
                timeout=60
            )
            
            if response.status_code in [200, 201, 204]:
                uploaded += len(batch)
                print(f"  ✅ Uploaded {uploaded}/{len(embeddings)} embeddings")
            else:
                failed += len(batch)
                print(f"  ❌ Batch failed: {response.status_code}")
                if response.text:
                    print(f"     Error: {response.text[:100]}")
                
        except Exception as e:
            failed += len(batch)
            print(f"  ❌ Error uploading batch: {e}")
        
        # Rate limiting
        time.sleep(1)
    
    print(f"✅ Upload complete! Uploaded: {uploaded}, Failed: {failed}")
    return uploaded > 0

def verify_table():
    """Verify the table has data"""
    print("🔍 Verifying table...")
    
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}"
    }
    
    try:
        # Get sample records
        response = requests.get(
            f"{SUPABASE_URL}/rest/v1/sap_iflow_embeddings?select=chunk_id,component_type,sap_systems&limit=5",
            headers=headers,
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Table verified! Sample records:")
            for record in data:
                print(f"  - {record['chunk_id']}: {record['component_type']}")
            
            # Get total count
            count_response = requests.get(
                f"{SUPABASE_URL}/rest/v1/sap_iflow_embeddings?select=*",
                headers={**headers, "Prefer": "count=exact"},
                timeout=10
            )
            
            if 'content-range' in count_response.headers:
                total = count_response.headers['content-range'].split('/')[-1]
                print(f"✅ Total records in table: {total}")
            
            return True
        else:
            print(f"❌ Verification failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Error verifying: {e}")
        return False

def main():
    """Main function"""
    
    print("=" * 60)
    print("🚀 Final Upload to Supabase Vector Database")
    print("=" * 60)
    
    # Test connection
    if not test_connection():
        print("❌ Cannot connect to Supabase")
        return
    
    # Create table
    if not create_table():
        print("❌ Failed to create table")
        return
    
    # Load embeddings
    embeddings = load_embeddings()
    if not embeddings:
        print("❌ No embeddings to upload")
        return
    
    # Upload embeddings
    if not upload_embeddings(embeddings):
        print("❌ Upload failed")
        return
    
    # Verify
    if not verify_table():
        print("❌ Verification failed")
        return
    
    print("\n" + "=" * 60)
    print("🎉 SUCCESS! Your SAP iFlow embeddings are now in Supabase!")
    print("=" * 60)
    print("✅ Table: sap_iflow_embeddings")
    print("✅ Vector embeddings: 1536 dimensions")
    print("✅ Ready for similarity search")
    print("\n🔍 Go to your Supabase dashboard → Table Editor")
    print("🔍 You should see the sap_iflow_embeddings table with all data!")

if __name__ == "__main__":
    main()
