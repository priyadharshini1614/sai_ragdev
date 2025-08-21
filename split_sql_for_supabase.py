"""
Split large SQL file into smaller batches for Supabase SQL Editor
"""

import os
import re

def split_sql_file():
    """Split insert_embeddings.sql into smaller files"""
    
    print("🔧 Splitting SQL file into smaller batches...")
    
    # Read the large SQL file
    with open('insert_embeddings.sql', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split by INSERT statements
    insert_statements = re.findall(r'INSERT INTO.*?;', content, re.DOTALL)
    
    print(f"Found {len(insert_statements)} INSERT statements")
    
    # Create table SQL (run this first)
    table_sql = """-- Enable vector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create table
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

-- Create indexes
CREATE INDEX IF NOT EXISTS idx_sap_iflow_chunk_id ON sap_iflow_embeddings (chunk_id);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_component_type ON sap_iflow_embeddings (component_type);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_embedding_cosine ON sap_iflow_embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
"""
    
    # Save table creation SQL
    with open('01_create_table.sql', 'w', encoding='utf-8') as f:
        f.write(table_sql)
    
    print("✅ Created: 01_create_table.sql")
    
    # Split INSERT statements into batches of 20
    batch_size = 20
    batch_num = 2  # Start from 02 since 01 is table creation
    
    for i in range(0, len(insert_statements), batch_size):
        batch = insert_statements[i:i + batch_size]
        
        # Create batch file
        batch_content = "-- Batch upload for SAP iFlow embeddings\n\n"
        batch_content += "\n".join(batch)
        
        filename = f"{batch_num:02d}_insert_batch_{i//batch_size + 1}.sql"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(batch_content)
        
        print(f"✅ Created: {filename} ({len(batch)} records)")
        batch_num += 1
    
    print(f"\n🎉 Split complete! Created {batch_num - 1} files")
    print("\n📋 Upload Instructions:")
    print("1. Run 01_create_table.sql first (creates table)")
    print("2. Then run each batch file in order (02, 03, 04, etc.)")
    print("3. Each batch uploads 20 embeddings")

def create_upload_instructions():
    """Create detailed upload instructions"""
    
    instructions = """
# 📋 Supabase Upload Instructions

## Step 1: Create Table
1. Go to Supabase Dashboard → SQL Editor
2. Copy and paste contents of `01_create_table.sql`
3. Click "Run"
4. ✅ Table should be created

## Step 2: Upload Embeddings in Batches
1. Copy and paste contents of `02_insert_batch_1.sql`
2. Click "Run" (uploads first 20 embeddings)
3. Copy and paste contents of `03_insert_batch_2.sql`
4. Click "Run" (uploads next 20 embeddings)
5. Continue with all batch files...

## Step 3: Verify Upload
After uploading all batches, run this query to verify:

```sql
SELECT COUNT(*) as total_embeddings FROM sap_iflow_embeddings;
```

You should see 426 total embeddings.

## Step 4: Test Similarity Search
```sql
SELECT 
    chunk_id,
    chunk_text,
    component_type
FROM sap_iflow_embeddings 
WHERE embedding IS NOT NULL 
LIMIT 5;
```

## 🚀 Alternative: Automated Upload Script
If you prefer automation, run: `python upload_batches_automatically.py`
"""
    
    with open('UPLOAD_INSTRUCTIONS.md', 'w', encoding='utf-8') as f:
        f.write(instructions)
    
    print("✅ Created: UPLOAD_INSTRUCTIONS.md")

def main():
    """Main function"""
    
    if not os.path.exists('insert_embeddings.sql'):
        print("❌ insert_embeddings.sql not found!")
        return
    
    split_sql_file()
    create_upload_instructions()
    
    print("\n🎯 Next Steps:")
    print("1. Go to Supabase Dashboard → SQL Editor")
    print("2. Upload 01_create_table.sql first")
    print("3. Then upload each batch file (02, 03, 04, etc.)")
    print("4. Check UPLOAD_INSTRUCTIONS.md for detailed steps")

if __name__ == "__main__":
    main()
