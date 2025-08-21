"""
Export SAP iFlow chunks to TSV format for easy Supabase upload
"""
import json
import csv
import re
import sys
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data_loader import SAP_iFlow_DataLoader

def clean_text_for_tsv(text: str) -> str:
    """Clean text for TSV format"""
    if not text:
        return ""
    
    # Remove control characters and normalize whitespace
    text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', '', text)
    text = re.sub(r'\s+', ' ', text)
    
    # Replace tabs and newlines that would break TSV
    text = text.replace('\t', ' ').replace('\n', ' ').replace('\r', ' ')
    
    # Normalize quotes
    text = text.replace('"', '"').replace('"', '"')
    text = text.replace(''', "'").replace(''', "'")
    
    return text.strip()

def extract_sap_systems(text: str) -> str:
    """Extract SAP systems mentioned in text"""
    text_lower = text.lower()
    sap_systems = []
    
    system_patterns = {
        'S4HANA': ['s4hana', 's/4hana', 's4 hana'],
        'SAP_ERP': ['sap erp', 'saperp'],
        'Ariba': ['ariba'],
        'SuccessFactors': ['successfactors', 'success factors'],
        'Concur': ['concur'],
        'SAP_CPI': ['sap cpi', 'cloud platform integration'],
        'SAP_Cloud': ['sap cloud', 'sapcloud']
    }
    
    for system, patterns in system_patterns.items():
        if any(pattern in text_lower for pattern in patterns):
            sap_systems.append(system)
    
    return ','.join(sap_systems)

def extract_technologies(text: str) -> str:
    """Extract technologies mentioned in text"""
    text_lower = text.lower()
    technologies = []
    
    tech_patterns = ['soap', 'rest', 'idoc', 'odata', 'json', 'xml', 'groovy', 'bpmn', 'http', 'https']
    
    for tech in tech_patterns:
        if tech in text_lower:
            technologies.append(tech.upper())
    
    return ','.join(list(set(technologies)))

def detect_component_type(instruction: str, input_text: str, output: str) -> str:
    """Detect SAP iFlow component type"""
    content = f"{instruction} {input_text} {output}".lower()
    
    patterns = {
        'groovy_script': ['groovy', 'script', 'function', 'def ', 'import com.sap'],
        'xml_config': ['<?xml', '<project', '<parameter', '<build', 'xmlns'],
        'properties': ['properties', '.properties', 'key=value', '#store'],
        'bpmn': ['bpmn', 'integration flow', 'iflow', 'process'],
        'mapping': ['mapping', 'transformation', 'message mapping'],
        'certificate': ['certificate', '.crt', 'x.509', 'digital signature'],
        'json_config': ['json', 'openapi', 'specification'],
        'endpoint': ['endpoint', 'adapter', 'receiver', 'sender'],
        'error_handling': ['error', 'exception', 'timeout', 'retry']
    }
    
    for component_type, keywords in patterns.items():
        if any(keyword in content for keyword in keywords):
            return component_type
    
    return 'general'

def create_chunk_text(instruction: str, input_text: str, output: str) -> str:
    """Create combined chunk text for embedding"""
    chunk_parts = []
    
    if instruction:
        chunk_parts.append(f"INSTRUCTION: {clean_text_for_tsv(instruction)}")
    
    if input_text:
        chunk_parts.append(f"CONTEXT: {clean_text_for_tsv(input_text)}")
    
    if output:
        clean_output = clean_text_for_tsv(output)
        # Truncate very long outputs
        if len(clean_output) > 2000:
            clean_output = clean_output[:2000] + "... [truncated]"
        chunk_parts.append(f"OUTPUT: {clean_output}")
    
    return " | ".join(chunk_parts)

def process_chunks_to_tsv(output_file: str = "sap_iflow_chunks.tsv"):
    """Process all chunks and export to TSV"""
    
    print("Loading SAP iFlow data...")
    data_loader = SAP_iFlow_DataLoader()
    chunks = data_loader.process_all_files()
    
    if not chunks:
        print("❌ No data found. Please check your JSON files.")
        return
    
    print(f"✓ Loaded {len(chunks)} chunks")
    
    # Prepare data for TSV
    tsv_data = []
    
    for i, chunk in enumerate(chunks):
        # Create comprehensive chunk text
        chunk_text = create_chunk_text(chunk.instruction, chunk.input_text, chunk.output)
        
        # Extract metadata
        sap_systems = extract_sap_systems(f"{chunk.instruction} {chunk.input_text}")
        technologies = extract_technologies(f"{chunk.instruction} {chunk.input_text} {chunk.output}")
        
        # Determine complexity score
        complexity_score = 1
        if len(chunk.output) > 1000:
            complexity_score += 1
        if 'groovy' in chunk_text.lower():
            complexity_score += 1
        if any(tech in technologies.lower() for tech in ['soap', 'rest', 'odata']):
            complexity_score += 1
        
        # Create metadata JSON
        metadata = {
            "has_code": any(keyword in chunk_text.lower() for keyword in ['groovy', 'script', 'function', 'import']),
            "has_xml": any(keyword in chunk_text.lower() for keyword in ['xml', 'xmlns', 'projectdescription']),
            "has_properties": 'properties' in chunk_text.lower(),
            "is_configuration": any(keyword in chunk_text.lower() for keyword in ['config', 'parameter', 'setting']),
            "is_integration": any(keyword in chunk_text.lower() for keyword in ['integration', 'iflow', 'bpmn']),
            "sap_systems": sap_systems.split(',') if sap_systems else [],
            "technologies": technologies.split(',') if technologies else [],
            "complexity_score": complexity_score,
            "chunk_length": len(chunk_text),
            "has_error_handling": 'error' in chunk_text.lower() or 'exception' in chunk_text.lower()
        }
        
        row = {
            'chunk_id': f"sap_iflow_{i:06d}",
            'chunk_text': chunk_text,
            'instruction': clean_text_for_tsv(chunk.instruction),
            'input_text': clean_text_for_tsv(chunk.input_text),
            'output': clean_text_for_tsv(chunk.output)[:1000] + ("..." if len(chunk.output) > 1000 else ""),  # Truncate for TSV
            'component_type': chunk.component_type,
            'file_source': chunk.file_source,
            'sap_systems': sap_systems,
            'technologies': technologies,
            'complexity_score': complexity_score,
            'chunk_length': len(chunk_text),
            'has_code': metadata["has_code"],
            'has_xml': metadata["has_xml"],
            'has_properties': metadata["has_properties"],
            'is_configuration': metadata["is_configuration"],
            'is_integration': metadata["is_integration"],
            'has_error_handling': metadata["has_error_handling"],
            'metadata_json': json.dumps(metadata, separators=(',', ':'))  # Compact JSON
        }
        
        tsv_data.append(row)
    
    # Create DataFrame and export to TSV
    df = pd.DataFrame(tsv_data)
    
    # Export to TSV
    df.to_csv(output_file, sep='\t', index=False, quoting=csv.QUOTE_MINIMAL, escapechar='\\')
    
    print(f"✓ Exported {len(tsv_data)} chunks to {output_file}")
    
    # Print statistics
    print("\n=== Export Statistics ===")
    print(f"Total chunks: {len(tsv_data)}")
    print(f"Component types: {df['component_type'].value_counts().to_dict()}")
    print(f"Average chunk length: {df['chunk_length'].mean():.0f} characters")
    print(f"Chunks with code: {df['has_code'].sum()}")
    print(f"Chunks with XML: {df['has_xml'].sum()}")
    print(f"Chunks with error handling: {df['has_error_handling'].sum()}")
    
    # Show sample of SAP systems and technologies
    all_sap_systems = []
    all_technologies = []
    
    for systems in df['sap_systems']:
        if systems:
            all_sap_systems.extend(systems.split(','))
    
    for techs in df['technologies']:
        if techs:
            all_technologies.extend(techs.split(','))
    
    if all_sap_systems:
        sap_counts = pd.Series(all_sap_systems).value_counts()
        print(f"SAP Systems found: {sap_counts.to_dict()}")
    
    if all_technologies:
        tech_counts = pd.Series(all_technologies).value_counts()
        print(f"Technologies found: {tech_counts.to_dict()}")
    
    return output_file

def create_supabase_sql_schema():
    """Create SQL schema for Supabase table"""
    
    schema_sql = """
-- Create table for SAP iFlow chunks
CREATE TABLE IF NOT EXISTS sap_iflow_chunks (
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
    complexity_score INTEGER DEFAULT 1,
    chunk_length INTEGER,
    has_code BOOLEAN DEFAULT FALSE,
    has_xml BOOLEAN DEFAULT FALSE,
    has_properties BOOLEAN DEFAULT FALSE,
    is_configuration BOOLEAN DEFAULT FALSE,
    is_integration BOOLEAN DEFAULT FALSE,
    has_error_handling BOOLEAN DEFAULT FALSE,
    metadata_json JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create indexes for better performance
CREATE INDEX IF NOT EXISTS idx_sap_iflow_chunk_id ON sap_iflow_chunks (chunk_id);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_component_type ON sap_iflow_chunks (component_type);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_sap_systems ON sap_iflow_chunks (sap_systems);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_technologies ON sap_iflow_chunks (technologies);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_complexity ON sap_iflow_chunks (complexity_score);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_metadata_gin ON sap_iflow_chunks USING gin (metadata_json);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_text_search ON sap_iflow_chunks USING gin (to_tsvector('english', chunk_text));

-- Create full-text search function
CREATE OR REPLACE FUNCTION search_sap_iflow_chunks(search_query TEXT, limit_count INTEGER DEFAULT 10)
RETURNS TABLE (
    chunk_id VARCHAR,
    chunk_text TEXT,
    component_type VARCHAR,
    sap_systems TEXT,
    technologies TEXT,
    rank REAL
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        c.chunk_id,
        c.chunk_text,
        c.component_type,
        c.sap_systems,
        c.technologies,
        ts_rank(to_tsvector('english', c.chunk_text), plainto_tsquery('english', search_query)) as rank
    FROM sap_iflow_chunks c
    WHERE to_tsvector('english', c.chunk_text) @@ plainto_tsquery('english', search_query)
    ORDER BY rank DESC
    LIMIT limit_count;
END;
$$ LANGUAGE plpgsql;
"""
    
    with open("supabase_schema.sql", "w") as f:
        f.write(schema_sql)
    
    print("✓ Created supabase_schema.sql")
    return "supabase_schema.sql"

def create_upload_instructions():
    """Create instructions for uploading to Supabase"""
    
    instructions = """
# SAP iFlow Chunks - Supabase Upload Instructions

## Files Created:
1. `sap_iflow_chunks.tsv` - Your data in TSV format
2. `supabase_schema.sql` - Database schema to create in Supabase

## Upload Steps:

### Option 1: Using Supabase Dashboard (Recommended)
1. Go to your Supabase project dashboard
2. Navigate to "SQL Editor"
3. Run the contents of `supabase_schema.sql` to create the table
4. Go to "Table Editor"
5. Find the `sap_iflow_chunks` table
6. Click "Insert" → "Import data from CSV"
7. Upload `sap_iflow_chunks.tsv`
8. Set delimiter to "Tab"
9. Map columns correctly and import

### Option 2: Using psql Command Line
```bash
# Connect to your Supabase database
psql "postgresql://postgres:[YOUR-PASSWORD]@db.[YOUR-PROJECT-REF].supabase.co:5432/postgres"

# Create the schema
\\i supabase_schema.sql

# Import the TSV file
\\copy sap_iflow_chunks(chunk_id, chunk_text, instruction, input_text, output, component_type, file_source, sap_systems, technologies, complexity_score, chunk_length, has_code, has_xml, has_properties, is_configuration, is_integration, has_error_handling, metadata_json) FROM 'sap_iflow_chunks.tsv' WITH (FORMAT csv, HEADER true, DELIMITER E'\\t');
```

### Option 3: Using Python Script
```python
import pandas as pd
from supabase import create_client

# Initialize Supabase client
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)

# Read TSV file
df = pd.read_csv('sap_iflow_chunks.tsv', sep='\\t')

# Convert to list of dictionaries
data = df.to_dict('records')

# Upload in batches
batch_size = 100
for i in range(0, len(data), batch_size):
    batch = data[i:i + batch_size]
    result = supabase.table('sap_iflow_chunks').insert(batch).execute()
    print(f"Uploaded batch {i//batch_size + 1}")
```

## After Upload:

### Test Your Data
```sql
-- Check total records
SELECT COUNT(*) FROM sap_iflow_chunks;

-- Check component type distribution
SELECT component_type, COUNT(*) 
FROM sap_iflow_chunks 
GROUP BY component_type 
ORDER BY COUNT(*) DESC;

-- Test full-text search
SELECT * FROM search_sap_iflow_chunks('groovy script invoice', 5);

-- Search by component type
SELECT chunk_id, instruction, component_type 
FROM sap_iflow_chunks 
WHERE component_type = 'groovy_script' 
LIMIT 5;
```

### Enable Vector Search (Optional)
If you want to add embeddings later:
```sql
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Add embedding column
ALTER TABLE sap_iflow_chunks 
ADD COLUMN embedding VECTOR(384);  -- Adjust dimensions as needed

-- Create vector index
CREATE INDEX ON sap_iflow_chunks 
USING ivfflat (embedding vector_cosine_ops) 
WITH (lists = 100);
```

## Data Structure:
- **chunk_id**: Unique identifier for each chunk
- **chunk_text**: Combined text for search/embedding
- **instruction**: Original instruction text
- **input_text**: Context/input text
- **output**: Generated output (truncated)
- **component_type**: Detected component type
- **sap_systems**: Comma-separated SAP systems
- **technologies**: Comma-separated technologies
- **complexity_score**: 1-4 complexity rating
- **metadata_json**: Full metadata as JSON
- **Boolean flags**: has_code, has_xml, etc.

Your data is now ready for upload to Supabase!
"""
    
    with open("UPLOAD_INSTRUCTIONS.md", "w", encoding='utf-8') as f:
        f.write(instructions)
    
    print("✓ Created UPLOAD_INSTRUCTIONS.md")

def main():
    """Main function"""
    print("=== SAP iFlow Chunks TSV Export ===\n")
    
    try:
        # Create TSV export
        tsv_file = process_chunks_to_tsv()
        
        # Create SQL schema
        schema_file = create_supabase_sql_schema()
        
        # Create upload instructions
        create_upload_instructions()
        
        print(f"\n🎉 Export completed successfully!")
        print(f"📁 Files created:")
        print(f"   - {tsv_file} (your data)")
        print(f"   - {schema_file} (database schema)")
        print(f"   - UPLOAD_INSTRUCTIONS.md (upload guide)")
        
        print(f"\n📊 Next steps:")
        print(f"1. Review the TSV file: {tsv_file}")
        print(f"2. Follow instructions in UPLOAD_INSTRUCTIONS.md")
        print(f"3. Upload to your Supabase database")
        
    except Exception as e:
        print(f"❌ Error during export: {e}")
        raise

if __name__ == "__main__":
    main()
