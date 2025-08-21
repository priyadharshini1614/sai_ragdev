"""
Fix Supabase connection issues and upload embeddings
Multiple connection methods to bypass network issues
"""

import os
import json
import csv
import logging
import time
import socket
import subprocess
from typing import List, Dict, Any

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class SupabaseConnectionFixer:
    """Fix and test Supabase connections"""
    
    def __init__(self):
        self.host = "db.dbtkffmwrjqmmevlhddk.supabase.co"
        self.port = 5432
        self.database = "postgres"
        self.user = "postgres"
        self.password = "Saiswathi6112003"
        
    def test_basic_connectivity(self):
        """Test basic network connectivity"""
        print("=== Testing Basic Connectivity ===")
        
        # Test internet
        try:
            socket.create_connection(("8.8.8.8", 53), timeout=5)
            print("OK: Internet connection working")
        except:
            print("ERROR: No internet connection")
            return False
        
        # Test DNS resolution
        try:
            ip = socket.gethostbyname(self.host)
            print(f"OK: DNS resolved {self.host} to {ip}")
        except Exception as e:
            print(f"ERROR: DNS resolution failed: {e}")
            self.try_dns_fix()
            return False
        
        # Test port connectivity
        try:
            sock = socket.create_connection((self.host, self.port), timeout=10)
            sock.close()
            print(f"OK: Port {self.port} is reachable")
            return True
        except Exception as e:
            print(f"ERROR: Port {self.port} not reachable: {e}")
            return False
    
    def try_dns_fix(self):
        """Try to fix DNS issues"""
        print("\n=== Trying DNS Fixes ===")
        
        # Try with Google DNS
        try:
            result = subprocess.run(['nslookup', self.host, '8.8.8.8'], 
                                  capture_output=True, text=True, timeout=10)
            if "Non-authoritative answer" in result.stdout:
                print("OK: Google DNS can resolve the host")
            else:
                print("ERROR: Even Google DNS cannot resolve")
        except:
            print("ERROR: Cannot test alternative DNS")
    
    def try_psycopg2_connection(self):
        """Try psycopg2 with different SSL settings"""
        print("\n=== Testing psycopg2 Connection ===")
        
        try:
            import psycopg2
        except ImportError:
            print("ERROR: psycopg2 not installed")
            return False
        
        # Try different connection configurations
        configs = [
            {"sslmode": "require"},
            {"sslmode": "prefer"},
            {"sslmode": "disable"},
            {"connect_timeout": 30, "sslmode": "require"},
        ]
        
        for i, extra_params in enumerate(configs, 1):
            try:
                print(f"Trying configuration {i}: {extra_params}")
                
                conn_params = {
                    'host': self.host,
                    'port': self.port,
                    'database': self.database,
                    'user': self.user,
                    'password': self.password,
                    **extra_params
                }
                
                connection = psycopg2.connect(**conn_params)
                
                # Test the connection
                with connection.cursor() as cursor:
                    cursor.execute("SELECT version();")
                    version = cursor.fetchone()[0]
                    print(f"SUCCESS: Connected with config {i}")
                    print(f"PostgreSQL: {version[:50]}...")
                
                connection.close()
                return conn_params
                
            except Exception as e:
                print(f"FAILED config {i}: {e}")
        
        return False
    
    def create_working_uploader(self, working_config):
        """Create uploader with working configuration"""
        
        uploader_code = f'''"""
Working Supabase uploader with fixed connection
Generated automatically by fix_supabase_connection.py
"""

import os
import json
import csv
import logging
import time
import psycopg2
from psycopg2.extras import RealDictCursor, execute_values

# Working connection configuration
DB_CONFIG = {working_config}

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_embeddings_from_file(file_path="sap_iflow_embeddings_output.tsv"):
    """Load embeddings from TSV file"""
    
    embeddings_data = []
    
    with open(file_path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter='\\t')
        
        for row in reader:
            # Parse embedding vector
            embedding_str = row.get('embedding_vector', '[]')
            try:
                embedding = json.loads(embedding_str)
                if len(embedding) != 1536:
                    continue
            except:
                continue
            
            data = {{
                'chunk_id': row.get('chunk_id', ''),
                'chunk_text': row.get('chunk_text', ''),
                'instruction': row.get('instruction', ''),
                'component_type': row.get('component_type', ''),
                'embedding': embedding
            }}
            
            embeddings_data.append(data)
    
    logger.info(f"Loaded {{len(embeddings_data)}} embeddings")
    return embeddings_data

def upload_embeddings():
    """Upload embeddings to Supabase"""
    
    # Connect to database
    logger.info("Connecting to Supabase...")
    connection = psycopg2.connect(**DB_CONFIG)
    
    try:
        # Setup database
        with connection.cursor() as cursor:
            cursor.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS sap_iflow_embeddings (
                    id SERIAL PRIMARY KEY,
                    chunk_id VARCHAR(255) UNIQUE NOT NULL,
                    chunk_text TEXT NOT NULL,
                    instruction TEXT,
                    component_type VARCHAR(100),
                    embedding VECTOR(1536),
                    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
                );
            """)
            
            connection.commit()
            logger.info("Database setup complete")
        
        # Load and upload embeddings
        embeddings_data = load_embeddings_from_file()
        
        if not embeddings_data:
            logger.error("No embeddings found")
            return
        
        # Upload in batches
        batch_size = 50
        total_uploaded = 0
        
        for i in range(0, len(embeddings_data), batch_size):
            batch = embeddings_data[i:i + batch_size]
            
            batch_values = []
            for data in batch:
                values = (
                    data['chunk_id'],
                    data['chunk_text'],
                    data['instruction'],
                    data['component_type'],
                    data['embedding']
                )
                batch_values.append(values)
            
            insert_sql = """
                INSERT INTO sap_iflow_embeddings (chunk_id, chunk_text, instruction, component_type, embedding)
                VALUES %s
                ON CONFLICT (chunk_id) DO UPDATE SET
                    chunk_text = EXCLUDED.chunk_text,
                    embedding = EXCLUDED.embedding
            """
            
            with connection.cursor() as cursor:
                execute_values(cursor, insert_sql, batch_values, page_size=batch_size)
                connection.commit()
            
            total_uploaded += len(batch)
            logger.info(f"Uploaded batch {{i//batch_size + 1}}: {{total_uploaded}}/{{len(embeddings_data)}}")
            
            time.sleep(0.1)
        
        logger.info(f"SUCCESS: Uploaded {{total_uploaded}} embeddings!")
        
        # Test similarity search
        with connection.cursor(cursor_factory=RealDictCursor) as cursor:
            cursor.execute("""
                SELECT chunk_id, chunk_text
                FROM sap_iflow_embeddings 
                WHERE embedding IS NOT NULL 
                LIMIT 3
            """)
            
            results = cursor.fetchall()
            logger.info("Sample uploaded data:")
            for result in results:
                logger.info(f"  {{result['chunk_id']}}: {{result['chunk_text'][:50]}}...")
        
    finally:
        connection.close()
        logger.info("Database connection closed")

if __name__ == "__main__":
    upload_embeddings()
'''
        
        with open('working_uploader.py', 'w') as f:
            f.write(uploader_code)
        
        print("Created working_uploader.py with fixed configuration")
    
    def run_diagnostics(self):
        """Run full diagnostics and create fixes"""
        
        print("=== Supabase Connection Diagnostics ===")
        
        # Test basic connectivity
        if not self.test_basic_connectivity():
            print("\nERROR: Basic connectivity failed")
            print("Solutions:")
            print("1. Check internet connection")
            print("2. Disable VPN/Firewall temporarily")
            print("3. Try from different network")
            print("4. Use SQL file method in Supabase dashboard")
            return False
        
        # Test psycopg2 connection
        working_config = self.try_psycopg2_connection()
        
        if working_config:
            print(f"\nSUCCESS: Found working configuration!")
            self.create_working_uploader(working_config)
            print("\nNext steps:")
            print("1. Run: python working_uploader.py")
            print("2. Your embeddings will be uploaded!")
            return True
        else:
            print("\nERROR: All psycopg2 configurations failed")
            print("Fallback: Use SQL file method")
            return False

def main():
    """Main function"""
    fixer = SupabaseConnectionFixer()
    fixer.run_diagnostics()

if __name__ == "__main__":
    main()
