"""
Test Supabase database connection
"""

import os
import psycopg2
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_connection():
    """Test database connection"""
    
    print("=== Testing Supabase Connection ===")
    
    # Get database credentials from .env
    db_host = os.getenv('DB_HOST')
    db_port = int(os.getenv('DB_PORT', 5432))
    db_name = os.getenv('DB_NAME', 'postgres')
    db_user = os.getenv('DB_USER', 'postgres')
    db_password = os.getenv('DB_PASSWORD')
    
    print(f"Host: {db_host}")
    print(f"Port: {db_port}")
    print(f"Database: {db_name}")
    print(f"User: {db_user}")
    
    if not db_password or db_password.startswith('your_'):
        print("ERROR: Database password not set in .env file")
        print("Please update DB_PASSWORD in your .env file with your actual Supabase password")
        return False
    
    print(f"Password: {db_password[:5]}... (first 5 chars)")
    
    try:
        print("\nAttempting connection...")
        connection = psycopg2.connect(
            host=db_host,
            port=db_port,
            database=db_name,
            user=db_user,
            password=db_password
        )
        
        # Test connection
        with connection.cursor() as cursor:
            cursor.execute("SELECT version();")
            version = cursor.fetchone()[0]
            print(f"SUCCESS: Connected to PostgreSQL")
            print(f"Version: {version[:50]}...")
        
        connection.close()
        return True
        
    except Exception as e:
        print(f"ERROR: Connection failed: {e}")
        return False

if __name__ == "__main__":
    test_connection()
