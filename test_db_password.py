"""
Test if your Supabase database password is correct
"""

import os
import psycopg2
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def test_db_password():
    """Test database connection with current password"""
    
    print("=== Testing Supabase Database Password ===")
    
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
    
    if not db_password:
        print("ERROR: No password found in .env file")
        return False
    
    if db_password.startswith('your_'):
        print("ERROR: Password still set to placeholder value")
        print("Please update DB_PASSWORD in your .env file")
        return False
    
    print(f"Password: {db_password[:3]}***{db_password[-3:]} (masked)")
    
    print("\nAttempting database connection...")
    
    try:
        # Try to connect
        connection = psycopg2.connect(
            host=db_host,
            port=db_port,
            database=db_name,
            user=db_user,
            password=db_password,
            connect_timeout=10
        )
        
        # Test the connection with a simple query
        with connection.cursor() as cursor:
            cursor.execute("SELECT version();")
            version = cursor.fetchone()[0]
            
            # Check if pgvector is available
            cursor.execute("SELECT 1 FROM pg_extension WHERE extname = 'vector';")
            vector_available = cursor.fetchone() is not None
            
            print("SUCCESS: Database connection established!")
            print(f"PostgreSQL version: {version.split(',')[0]}")
            print(f"pgvector extension: {'Available' if vector_available else 'Not installed'}")
        
        connection.close()
        print("\nYour database password is CORRECT!")
        return True
        
    except psycopg2.OperationalError as e:
        error_msg = str(e)
        print(f"CONNECTION FAILED: {error_msg}")
        
        if "authentication failed" in error_msg.lower():
            print("\nISSUE: Authentication failed - password is INCORRECT")
            print("Please check your Supabase database password")
        elif "no such host" in error_msg.lower():
            print("\nISSUE: Cannot resolve hostname")
            print("Please check your internet connection")
        elif "timeout" in error_msg.lower():
            print("\nISSUE: Connection timeout")
            print("Please check your internet connection and firewall")
        else:
            print(f"\nISSUE: {error_msg}")
        
        return False
        
    except Exception as e:
        print(f"UNEXPECTED ERROR: {e}")
        return False

def show_connection_info():
    """Show how to find your Supabase password"""
    print("\n=== How to Find Your Supabase Database Password ===")
    print("1. Go to your Supabase dashboard")
    print("2. Select your project")
    print("3. Go to Settings > Database")
    print("4. Look for 'Database Password' section")
    print("5. If you forgot it, you can reset it there")
    print("\nAlternatively:")
    print("1. Go to Settings > API")
    print("2. Look for the connection string")
    print("3. The password is in the connection string")

if __name__ == "__main__":
    success = test_db_password()
    
    if not success:
        show_connection_info()
    else:
        print("\nNext step: Run the upload script!")
        print("python upload_embeddings_simple.py")
