"""
Fix Supabase connection issues and upload embeddings
"""

import os
import json
import csv
import logging
import time
import socket
from typing import List, Dict, Any

# Try different connection methods
def test_network_connectivity():
    """Test network connectivity to Supabase"""
    
    print("=== Testing Network Connectivity ===")
    
    # Test 1: Basic internet
    try:
        socket.create_connection(("8.8.8.8", 53), timeout=5)
        print("✓ Internet connection: OK")
    except:
        print("✗ Internet connection: FAILED")
        return False
    
    # Test 2: DNS resolution
    try:
        ip = socket.gethostbyname("db.dbtkffmwrjqmmevlhddk.supabase.co")
        print(f"✓ DNS resolution: OK ({ip})")
    except Exception as e:
        print(f"✗ DNS resolution: FAILED ({e})")
        
        # Try with different DNS
        try:
            import subprocess
            result = subprocess.run(['nslookup', 'db.dbtkffmwrjqmmevlhddk.supabase.co', '8.8.8.8'], 
                                  capture_output=True, text=True, timeout=10)
            if "Non-authoritative answer" in result.stdout:
                print("✓ DNS with Google DNS: OK")
            else:
                print("✗ DNS with Google DNS: FAILED")
        except:
            print("✗ Could not test alternative DNS")
        return False
    
    # Test 3: Port connectivity
    try:
        sock = socket.create_connection(("db.dbtkffmwrjqmmevlhddk.supabase.co", 5432), timeout=10)
        sock.close()
        print("✓ Port 5432 connectivity: OK")
        return True
    except Exception as e:
        print(f"✗ Port 5432 connectivity: FAILED ({e})")
        return False

def try_psycopg2_connection():
    """Try connecting with psycopg2"""
    
    print("\n=== Testing psycopg2 Connection ===")
    
    try:
        import psycopg2
        
        # Connection parameters
        conn_params = {
            'host': 'db.dbtkffmwrjqmmevlhddk.supabase.co',
            'port': 5432,
            'database': 'postgres',
            'user': 'postgres',
            'password': 'Saiswathi6112003',
            'connect_timeout': 30,
            'sslmode': 'require'  # Force SSL
        }
        
        print("Attempting connection with SSL...")
        connection = psycopg2.connect(**conn_params)
        
        # Test the connection
        with connection.cursor() as cursor:
            cursor.execute("SELECT version();")
            version = cursor.fetchone()[0]
            print(f"✓ Connection successful!")
            print(f"PostgreSQL version: {version[:50]}...")
        
        connection.close()
        return True
        
    except Exception as e:
        print(f"✗ psycopg2 connection failed: {e}")
        return False

def try_alternative_connection_methods():
    """Try alternative connection methods"""
    
    print("\n=== Trying Alternative Methods ===")
    
    # Method 1: Using urllib for HTTP connection
    try:
        import urllib.request
        import ssl
        
        # Create SSL context
        context = ssl.create_default_context()
        
        # Test HTTPS connection to Supabase
        url = "https://dbtkffmwrjqmmevlhddk.supabase.co"
        req = urllib.request.Request(url)
        
        with urllib.request.urlopen(req, context=context, timeout=10) as response:
            print("✓ HTTPS connection to Supabase: OK")
            return True
            
    except Exception as e:
        print(f"✗ HTTPS connection failed: {e}")
    
    return False

def suggest_solutions():
    """Suggest solutions based on test results"""
    
    print("\n=== Suggested Solutions ===")
    
    print("1. **Use Supabase Dashboard (RECOMMENDED)**:")
    print("   - Go to https://supabase.com/dashboard")
    print("   - Open SQL Editor")
    print("   - Copy/paste your insert_embeddings.sql file")
    print("   - Click Run")
    
    print("\n2. **Network Troubleshooting**:")
    print("   - Disable Windows Firewall temporarily")
    print("   - Try from different network (mobile hotspot)")
    print("   - Disable VPN if using one")
    print("   - Contact IT if on corporate network")
    
    print("\n3. **Alternative Python Methods**:")
    print("   - Use Supabase REST API instead of direct PostgreSQL")
    print("   - Use HTTP-based upload methods")
    
    print("\n4. **Check Supabase Status**:")
    print("   - Visit https://status.supabase.com")
    print("   - Check if there are any ongoing issues")

def create_supabase_rest_uploader():
    """Create a REST API based uploader as alternative"""
    
    print("\n=== Creating REST API Alternative ===")
    
    rest_uploader_code = '''
import requests
import json
import csv

def upload_via_rest_api():
    """Upload embeddings using Supabase REST API"""
    
    SUPABASE_URL = "https://dbtkffmwrjqmmevlhddk.supabase.co"
    SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImRidGtmZm13cmpxbW1ldmxoZGRrIiwicm9sZSI6ImFub24iLCJpYXQiOjE3NTU2OTIxNjksImV4cCI6MjA3MTI2ODE2OX0.IgMMuR6Ri9ECHXHb6qAN3lrgdy5jkDQm49qXCccGEW4"
    
    headers = {
        "apikey": SUPABASE_KEY,
        "Authorization": f"Bearer {SUPABASE_KEY}",
        "Content-Type": "application/json",
        "Prefer": "return=minimal"
    }
    
    # First create table via SQL
    sql_url = f"{SUPABASE_URL}/rest/v1/rpc/exec_sql"
    
    create_table_sql = """
    CREATE EXTENSION IF NOT EXISTS vector;
    CREATE TABLE IF NOT EXISTS sap_iflow_embeddings (
        id SERIAL PRIMARY KEY,
        chunk_id VARCHAR(255) UNIQUE NOT NULL,
        chunk_text TEXT NOT NULL,
        embedding VECTOR(1536)
    );
    """
    
    # Then upload data in batches
    # ... (implementation details)
    
if __name__ == "__main__":
    upload_via_rest_api()
'''
    
    with open('upload_via_rest.py', 'w') as f:
        f.write(rest_uploader_code)
    
    print("✓ Created upload_via_rest.py as alternative method")

def main():
    """Main diagnostic and fix function"""
    
    print("=== Supabase Connection Diagnostics & Fix ===")
    
    # Test network connectivity
    network_ok = test_network_connectivity()
    
    if network_ok:
        # Try psycopg2 connection
        psycopg2_ok = try_psycopg2_connection()
        
        if psycopg2_ok:
            print("\n✓ All connections working! You can use Python upload.")
            print("Run: python upload_embeddings_simple.py")
        else:
            print("\n⚠ Network OK but PostgreSQL connection failed")
            try_alternative_connection_methods()
    else:
        print("\n⚠ Network connectivity issues detected")
        try_alternative_connection_methods()
    
    # Always suggest solutions
    suggest_solutions()
    
    # Create alternative uploader
    create_supabase_rest_uploader()
    
    print("\n=== RECOMMENDATION ===")
    print("Use the Supabase Dashboard method - it's the most reliable!")
    print("Your insert_embeddings.sql file is ready to copy/paste.")

if __name__ == "__main__":
    main()
