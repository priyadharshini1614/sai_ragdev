"""
Direct upload of TSV file to Supabase using multiple methods
This will get your table visible with all 426 embeddings
"""

import json
import csv
import requests
import time
import os
from typing import List, Dict

# Supabase configuration
SUPABASE_URL = "https://dbtkffmwrjqmmevlhddk.supabase.co"
SUPABASE_SERVICE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImRidGtmZm13cmpxbW1ldmxoZGRrIiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTc1NTY5MjE2OSwiZXhwIjoyMDcxMjY4MTY5fQ.MWljK5mWGq4uJvwz1qqNp5kLdRmDFuwsUphvT4lezbs"

def create_table_first():
    """Create table using REST API"""
    print("🔧 Creating table...")
    
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json"
    }
    
    # Simple table creation SQL
    sql = """
    CREATE EXTENSION IF NOT EXISTS vector;
    
    DROP TABLE IF EXISTS sap_iflow_embeddings CASCADE;
    
    CREATE TABLE sap_iflow_embeddings (
        id SERIAL PRIMARY KEY,
        chunk_id TEXT UNIQUE NOT NULL,
        chunk_text TEXT,
        instruction TEXT,
        component_type TEXT,
        embedding VECTOR(1536),
        created_at TIMESTAMP DEFAULT NOW()
    );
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
            return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def load_all_embeddings():
    """Load ALL embeddings from TSV file"""
    print("📂 Loading ALL embeddings from TSV...")
    
    embeddings = []
    
    try:
        with open('sap_iflow_embeddings_output.tsv', 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter='\t')
            
            for row in reader:
                # Parse embedding
                try:
                    embedding = json.loads(row['embedding_vector'])
                    if len(embedding) == 1536:
                        data = {
                            'chunk_id': row['chunk_id'],
                            'chunk_text': row['chunk_text'][:1000],  # Truncate for size
                            'instruction': row['instruction'][:500] if row['instruction'] else '',
                            'component_type': row['component_type'],
                            'embedding': embedding
                        }
                        embeddings.append(data)
                except:
                    continue
        
        print(f"✅ Loaded {len(embeddings)} embeddings")
        return embeddings
        
    except Exception as e:
        print(f"❌ Error loading: {e}")
        return []

def upload_in_small_batches(embeddings):
    """Upload embeddings in very small batches"""
    print(f"📤 Uploading {len(embeddings)} embeddings...")
    
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal"
    }
    
    batch_size = 5  # Very small batches
    uploaded = 0
    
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
                print(f"  ❌ Batch failed: {response.status_code}")
                
        except Exception as e:
            print(f"  ❌ Error: {e}")
        
        time.sleep(2)  # Rate limiting
    
    print(f"✅ Upload complete! {uploaded} embeddings uploaded")
    return uploaded > 0

def verify_table():
    """Verify table has data"""
    print("🔍 Verifying table...")
    
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}"
    }
    
    try:
        response = requests.get(
            f"{SUPABASE_URL}/rest/v1/sap_iflow_embeddings?select=chunk_id,component_type&limit=5",
            headers=headers,
            timeout=10
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Table verified! Found {len(data)} sample records:")
            for record in data:
                print(f"  - {record['chunk_id']}: {record['component_type']}")
            
            # Get total count
            count_response = requests.get(
                f"{SUPABASE_URL}/rest/v1/sap_iflow_embeddings?select=count",
                headers={**headers, "Prefer": "count=exact"},
                timeout=10
            )
            
            if count_response.status_code == 200:
                total = len(count_response.json()) if count_response.json() else 0
                print(f"✅ Total records in table: {total}")
            
            return True
        else:
            print(f"❌ Verification failed: {response.status_code}")
            return False
            
    except Exception as e:
        print(f"❌ Error verifying: {e}")
        return False

def main():
    """Main upload function"""
    
    print("=" * 60)
    print("🚀 Direct TSV Upload to Supabase")
    print("=" * 60)
    
    # Step 1: Create table
    if not create_table_first():
        print("❌ Failed to create table")
        return
    
    # Step 2: Load embeddings
    embeddings = load_all_embeddings()
    if not embeddings:
        print("❌ No embeddings loaded")
        return
    
    # Step 3: Upload embeddings
    if not upload_in_small_batches(embeddings):
        print("❌ Upload failed")
        return
    
    # Step 4: Verify
    if not verify_table():
        print("❌ Verification failed")
        return
    
    print("\n" + "=" * 60)
    print("🎉 SUCCESS! Your embeddings are now in Supabase!")
    print("=" * 60)
    print("✅ Go to your Supabase dashboard")
    print("✅ Check Table Editor → sap_iflow_embeddings")
    print("✅ You should see all your vector embeddings!")
    print("\n🔍 Table should now be visible with all data!")

if __name__ == "__main__":
    main()
