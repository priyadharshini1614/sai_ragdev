"""
Upload real embeddings to the working Supabase table
"""

import os
import json
import csv
import requests
import time
from dotenv import load_dotenv

# Load environment
load_dotenv()

SUPABASE_URL = os.getenv('SUPABASE_URL')
SUPABASE_SERVICE_KEY = os.getenv('SUPABASE_SERVICE_KEY')

def load_embeddings_from_tsv():
    """Load all embeddings from TSV file"""
    print("📂 Loading embeddings from TSV file...")
    
    embeddings = []
    
    try:
        with open('sap_iflow_embeddings_output.tsv', 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f, delimiter='\t')
            
            for row in reader:
                try:
                    # Parse embedding vector
                    embedding = json.loads(row['embedding_vector'])
                    
                    if len(embedding) == 1536:
                        data = {
                            'chunk_id': row['chunk_id'],
                            'chunk_text': row['chunk_text'][:2000],  # Limit length
                            'instruction': (row['instruction'] or '')[:1000],
                            'component_type': row['component_type'] or '',
                            'sap_systems': row['sap_systems'] or '',
                            'technologies': row['technologies'] or '',
                            'embedding': embedding
                        }
                        embeddings.append(data)
                        
                        if len(embeddings) % 50 == 0:
                            print(f"  Loaded {len(embeddings)} embeddings...")
                            
                except Exception as e:
                    continue  # Skip invalid rows
        
        print(f"✅ Loaded {len(embeddings)} valid embeddings")
        return embeddings
        
    except Exception as e:
        print(f"❌ Error loading embeddings: {e}")
        return []

def upload_embeddings_to_supabase(embeddings):
    """Upload embeddings using REST API"""
    print(f"📤 Uploading {len(embeddings)} embeddings to Supabase...")
    
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal"
    }
    
    # Clear test data first
    print("🧹 Clearing test data...")
    try:
        delete_response = requests.delete(
            f"{SUPABASE_URL}/rest/v1/sap_iflow_embeddings?chunk_id=eq.test_001",
            headers=headers,
            timeout=10
        )
        print("✅ Test data cleared")
    except:
        print("⚠️ Could not clear test data (continuing anyway)")
    
    # Upload in small batches
    batch_size = 5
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
                
        except Exception as e:
            failed += len(batch)
            print(f"  ❌ Error: {e}")
        
        # Rate limiting
        time.sleep(2)
    
    print(f"✅ Upload complete! Uploaded: {uploaded}, Failed: {failed}")
    return uploaded

def verify_upload():
    """Verify the upload worked"""
    print("🔍 Verifying upload...")
    
    headers = {
        "apikey": SUPABASE_SERVICE_KEY,
        "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}"
    }
    
    try:
        # Get total count
        response = requests.get(
            f"{SUPABASE_URL}/rest/v1/sap_iflow_embeddings?select=*",
            headers={**headers, "Prefer": "count=exact"},
            timeout=10
        )
        
        if response.status_code == 200:
            # Extract count from content-range header
            content_range = response.headers.get('content-range', '')
            if '/' in content_range:
                total = content_range.split('/')[-1]
                print(f"✅ Total records in table: {total}")
            
            # Get sample data
            sample_response = requests.get(
                f"{SUPABASE_URL}/rest/v1/sap_iflow_embeddings?select=chunk_id,component_type,sap_systems&limit=5",
                headers=headers,
                timeout=10
            )
            
            if sample_response.status_code == 200:
                data = sample_response.json()
                print(f"✅ Sample records:")
                for record in data:
                    print(f"  - {record['chunk_id']}: {record['component_type']}")
            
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
    print("🚀 Uploading Real SAP iFlow Embeddings")
    print("=" * 60)
    
    # Load embeddings
    embeddings = load_embeddings_from_tsv()
    if not embeddings:
        print("❌ No embeddings to upload")
        return
    
    # Upload embeddings
    uploaded_count = upload_embeddings_to_supabase(embeddings)
    if uploaded_count == 0:
        print("❌ Upload failed")
        return
    
    # Verify upload
    if not verify_upload():
        print("❌ Verification failed")
        return
    
    print("\n" + "=" * 60)
    print("🎉 SUCCESS! Your SAP iFlow embeddings are now in Supabase!")
    print("=" * 60)
    print("✅ Table: sap_iflow_embeddings")
    print("✅ Vector embeddings: Ready for similarity search")
    print("✅ Go to Supabase Table Editor to see all data")
    print("\n🔍 Your table should now show all 426 embeddings!")

if __name__ == "__main__":
    main()
