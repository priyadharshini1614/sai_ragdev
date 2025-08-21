"""
Simple test to check if we can connect to Supabase
"""

import requests
import os
from dotenv import load_dotenv

load_dotenv()

SUPABASE_URL = os.getenv('SUPABASE_URL')
SUPABASE_SERVICE_KEY = os.getenv('SUPABASE_SERVICE_KEY')

print("Testing Supabase connection...")
print(f"URL: {SUPABASE_URL}")
print(f"Key: {SUPABASE_SERVICE_KEY[:20]}...")

headers = {
    "apikey": SUPABASE_SERVICE_KEY,
    "Authorization": f"Bearer {SUPABASE_SERVICE_KEY}",
    "Content-Type": "application/json"
}

try:
    response = requests.get(f"{SUPABASE_URL}/rest/v1/", headers=headers, timeout=10)
    print(f"Status: {response.status_code}")
    if response.status_code == 200:
        print("SUCCESS: Connection works!")
    else:
        print(f"FAILED: {response.text}")
except Exception as e:
    print(f"ERROR: {e}")
