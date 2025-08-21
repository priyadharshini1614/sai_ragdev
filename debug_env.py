"""
Debug .env file loading
"""
import os
from dotenv import load_dotenv

def debug_env():
    """Debug environment variables"""
    
    print("=== Environment Variables Debug ===")
    
    # Check if .env file exists
    if os.path.exists('.env'):
        print("OK: .env file exists")
        
        # Show file contents (without sensitive data)
        with open('.env', 'r') as f:
            lines = f.readlines()
        
        print(f"File has {len(lines)} lines")
        print("Variables found:")
        for line in lines:
            line = line.strip()
            if line and not line.startswith('#'):
                if '=' in line:
                    key = line.split('=')[0]
                    print(f"  - {key}")
    else:
        print("ERROR: .env file not found")
        return
    
    # Load environment variables
    load_dotenv()
    
    # Check specific variables
    variables_to_check = [
        'SUPABASE_URL',
        'SUPABASE_ANON_KEY', 
        'SUPABASE_DB_PASSWORD',
        'SUPABASE_PROJECT_URL',
        'SUPABASE_API_KEY',
        'DATABASE_URL'
    ]
    
    print("\nEnvironment variable status:")
    for var in variables_to_check:
        value = os.getenv(var)
        if value:
            # Show first few characters for security
            display_value = value[:20] + "..." if len(value) > 20 else value
            print(f"  {var}: {display_value}")
        else:
            print(f"  {var}: NOT FOUND")
    
    # Try to extract database info from any URL found
    print("\nTrying to extract database connection info:")
    
    # Check for any Supabase URL
    supabase_url = os.getenv('SUPABASE_URL') or os.getenv('SUPABASE_PROJECT_URL')
    if supabase_url:
        print(f"Found Supabase URL: {supabase_url}")
        
        # Extract project reference
        if '.supabase.co' in supabase_url:
            project_ref = supabase_url.replace('https://', '').replace('.supabase.co', '')
            db_host = f'db.{project_ref}.supabase.co'
            print(f"Extracted project ref: {project_ref}")
            print(f"Database host would be: {db_host}")
    
    # Check for database password
    db_password = os.getenv('SUPABASE_DB_PASSWORD') or os.getenv('DB_PASSWORD')
    if db_password:
        print(f"Database password found: {db_password[:5]}...")
    else:
        print("No database password found")

if __name__ == "__main__":
    debug_env()
