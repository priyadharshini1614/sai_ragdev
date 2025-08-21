"""
Generate OpenAI embeddings for SAP iFlow chunks and export to TSV
Simple approach using OpenAI API - no heavy dependencies required
"""
import json
import csv
import re
import sys
import time
import requests
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data_loader import SAP_iFlow_DataLoader
from config import config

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

def create_chunk_text(instruction: str, input_text: str, output: str) -> str:
    """Create combined chunk text for embedding"""
    chunk_parts = []
    
    if instruction:
        chunk_parts.append(f"INSTRUCTION: {clean_text_for_tsv(instruction)}")
    
    if input_text:
        chunk_parts.append(f"CONTEXT: {clean_text_for_tsv(input_text)}")
    
    if output:
        clean_output = clean_text_for_tsv(output)
        # Truncate very long outputs for embedding
        if len(clean_output) > 2000:
            clean_output = clean_output[:2000] + "... [truncated]"
        chunk_parts.append(f"OUTPUT: {clean_output}")
    
    return " | ".join(chunk_parts)

def get_openai_embedding(text: str, api_key: str, model: str = "text-embedding-ada-002") -> List[float]:
    """Get embedding from OpenAI API"""
    
    url = "https://api.openai.com/v1/embeddings"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    }
    
    data = {
        "input": text,
        "model": model
    }
    
    response = requests.post(url, headers=headers, json=data)
    
    if response.status_code == 200:
        result = response.json()
        return result["data"][0]["embedding"]
    else:
        raise Exception(f"OpenAI API error: {response.status_code} - {response.text}")

def generate_openai_embeddings_batch(texts: List[str], api_key: str, batch_size: int = 100) -> List[List[float]]:
    """Generate embeddings in batches using OpenAI API"""
    
    all_embeddings = []
    
    for i in tqdm(range(0, len(texts), batch_size), desc="Generating embeddings"):
        batch_texts = texts[i:i + batch_size]
        
        try:
            # For batch processing, we can send multiple texts at once
            url = "https://api.openai.com/v1/embeddings"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json"
            }
            
            data = {
                "input": batch_texts,
                "model": "text-embedding-ada-002"
            }
            
            response = requests.post(url, headers=headers, json=data)
            
            if response.status_code == 200:
                result = response.json()
                batch_embeddings = [item["embedding"] for item in result["data"]]
                all_embeddings.extend(batch_embeddings)
                
                # Rate limiting - be respectful to OpenAI API
                time.sleep(1)
                
            else:
                print(f"❌ API error for batch {i//batch_size + 1}: {response.status_code}")
                # Add empty embeddings for failed batch
                all_embeddings.extend([[0.0] * 1536 for _ in batch_texts])
                
        except Exception as e:
            print(f"❌ Error processing batch {i//batch_size + 1}: {e}")
            # Add empty embeddings for failed batch
            all_embeddings.extend([[0.0] * 1536 for _ in batch_texts])
    
    return all_embeddings

def vector_to_string(vector: List[float]) -> str:
    """Convert vector to string format for TSV"""
    return json.dumps(vector, separators=(',', ':'))

def create_openai_embeddings_tsv(output_file: str = "sap_iflow_openai_embeddings.tsv"):
    """Create TSV file with OpenAI embeddings"""
    
    print("=== SAP iFlow OpenAI Embeddings Generation ===\n")
    
    # Check API key
    if not config.OPENAI_API_KEY:
        print("❌ OpenAI API key not found in configuration!")
        print("Please set OPENAI_API_KEY in your .env file")
        return
    
    print("✓ OpenAI API key found")
    
    # Load data
    print("📁 Loading SAP iFlow data...")
    data_loader = SAP_iFlow_DataLoader()
    chunks = data_loader.process_all_files()
    
    if not chunks:
        print("❌ No data found. Please check your JSON files.")
        return
    
    print(f"✓ Loaded {len(chunks)} chunks")
    
    # Prepare texts for embedding
    texts = []
    for chunk in chunks:
        chunk_text = create_chunk_text(chunk.instruction, chunk.input_text, chunk.output)
        chunk.chunk_text = chunk_text  # Update chunk with processed text
        texts.append(chunk_text)
    
    print(f"📝 Prepared {len(texts)} texts for embedding")
    
    # Generate embeddings
    print("🤖 Generating OpenAI embeddings...")
    print("⏱️  This may take a few minutes depending on API rate limits...")
    
    start_time = time.time()
    
    try:
        embeddings = generate_openai_embeddings_batch(texts, config.OPENAI_API_KEY, batch_size=50)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        print(f"✓ Generated {len(embeddings)} embeddings")
        print(f"  Processing time: {processing_time:.2f}s")
        print(f"  Speed: {len(texts) / processing_time:.1f} texts/sec")
        print(f"  Dimensions: 1536 (OpenAI ada-002)")
        
    except Exception as e:
        print(f"❌ Error generating embeddings: {e}")
        return
    
    # Create TSV data
    print("📊 Creating TSV file...")
    
    tsv_data = []
    
    for i, chunk in enumerate(tqdm(chunks, desc="Processing chunks")):
        # Extract metadata
        sap_systems = extract_sap_systems(f"{chunk.instruction} {chunk.input_text}")
        technologies = extract_technologies(f"{chunk.instruction} {chunk.input_text} {chunk.output}")
        
        # Calculate complexity score
        complexity_score = 1
        if len(chunk.output) > 1000:
            complexity_score += 1
        if 'groovy' in chunk.chunk_text.lower():
            complexity_score += 1
        if any(tech in technologies.lower() for tech in ['soap', 'rest', 'odata']):
            complexity_score += 1
        
        # Create metadata JSON
        metadata = {
            "has_code": any(keyword in chunk.chunk_text.lower() for keyword in ['groovy', 'script', 'function', 'import']),
            "has_xml": any(keyword in chunk.chunk_text.lower() for keyword in ['xml', 'xmlns', 'projectdescription']),
            "has_properties": 'properties' in chunk.chunk_text.lower(),
            "is_configuration": any(keyword in chunk.chunk_text.lower() for keyword in ['config', 'parameter', 'setting']),
            "is_integration": any(keyword in chunk.chunk_text.lower() for keyword in ['integration', 'iflow', 'bpmn']),
            "sap_systems": sap_systems.split(',') if sap_systems else [],
            "technologies": technologies.split(',') if technologies else [],
            "complexity_score": complexity_score,
            "chunk_length": len(chunk.chunk_text),
            "has_error_handling": 'error' in chunk.chunk_text.lower() or 'exception' in chunk.chunk_text.lower(),
            "embedding_model": "openai_ada_002",
            "embedding_dimensions": 1536
        }
        
        # Convert embedding to string
        embedding_vector = vector_to_string(embeddings[i])
        
        row = {
            'chunk_id': f"sap_iflow_{i:06d}_openai",
            'chunk_text': chunk.chunk_text,
            'instruction': clean_text_for_tsv(chunk.instruction),
            'input_text': clean_text_for_tsv(chunk.input_text),
            'output': clean_text_for_tsv(chunk.output)[:1000] + ("..." if len(chunk.output) > 1000 else ""),
            'component_type': chunk.component_type,
            'file_source': chunk.file_source,
            'sap_systems': sap_systems,
            'technologies': technologies,
            'complexity_score': complexity_score,
            'chunk_length': len(chunk.chunk_text),
            'has_code': metadata["has_code"],
            'has_xml': metadata["has_xml"],
            'has_properties': metadata["has_properties"],
            'is_configuration': metadata["is_configuration"],
            'is_integration': metadata["is_integration"],
            'has_error_handling': metadata["has_error_handling"],
            'embedding_model': 'openai_ada_002',
            'embedding_dimensions': 1536,
            'embedding_vector': embedding_vector,
            'metadata_json': json.dumps(metadata, separators=(',', ':'))
        }
        
        tsv_data.append(row)
    
    # Create DataFrame and export to TSV
    df = pd.DataFrame(tsv_data)
    df.to_csv(output_file, sep='\t', index=False, quoting=csv.QUOTE_MINIMAL, escapechar='\\')
    
    print(f"✓ Exported {len(tsv_data)} embedded chunks to {output_file}")
    
    # Create SQL schema
    create_openai_schema()
    
    # Print summary
    print(f"\n=== Generation Summary ===")
    print(f"Total chunks processed: {len(chunks)}")
    print(f"Embedding model: OpenAI text-embedding-ada-002")
    print(f"Dimensions: 1536")
    print(f"Processing time: {processing_time:.2f}s")
    print(f"Estimated cost: ${len(chunks) * 0.0001:.4f} USD")
    
    # Print statistics
    stats = data_loader.get_statistics()
    print(f"\nComponent types: {stats['component_types']}")
    
    return tsv_data

def create_openai_schema():
    """Create SQL schema for OpenAI embeddings"""
    
    schema_sql = """
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create table for SAP iFlow chunks with OpenAI embeddings (1536D)
CREATE TABLE IF NOT EXISTS sap_iflow_openai_embeddings (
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
    embedding_model VARCHAR(100) DEFAULT 'openai_ada_002',
    embedding_dimensions INTEGER DEFAULT 1536,
    embedding_vector VECTOR(1536),
    metadata_json JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create indexes for OpenAI embeddings
CREATE INDEX IF NOT EXISTS idx_sap_iflow_openai_chunk_id ON sap_iflow_openai_embeddings (chunk_id);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_openai_component_type ON sap_iflow_openai_embeddings (component_type);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_openai_sap_systems ON sap_iflow_openai_embeddings (sap_systems);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_openai_technologies ON sap_iflow_openai_embeddings (technologies);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_openai_embedding_cosine ON sap_iflow_openai_embeddings 
    USING ivfflat (embedding_vector vector_cosine_ops) WITH (lists = 100);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_openai_embedding_ip ON sap_iflow_openai_embeddings 
    USING ivfflat (embedding_vector vector_ip_ops) WITH (lists = 100);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_openai_metadata_gin ON sap_iflow_openai_embeddings USING gin (metadata_json);

-- Create similarity search function for OpenAI embeddings
CREATE OR REPLACE FUNCTION search_similar_openai(
    query_embedding VECTOR(1536),
    similarity_threshold FLOAT DEFAULT 0.7,
    result_limit INTEGER DEFAULT 10,
    component_filter VARCHAR DEFAULT NULL
)
RETURNS TABLE (
    chunk_id VARCHAR,
    chunk_text TEXT,
    component_type VARCHAR,
    sap_systems TEXT,
    technologies TEXT,
    similarity_score FLOAT
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        e.chunk_id,
        e.chunk_text,
        e.component_type,
        e.sap_systems,
        e.technologies,
        1 - (e.embedding_vector <=> query_embedding) as similarity_score
    FROM sap_iflow_openai_embeddings e
    WHERE 
        (component_filter IS NULL OR e.component_type = component_filter)
        AND 1 - (e.embedding_vector <=> query_embedding) >= similarity_threshold
    ORDER BY e.embedding_vector <=> query_embedding
    LIMIT result_limit;
END;
$$ LANGUAGE plpgsql;

-- Create text search function
CREATE OR REPLACE FUNCTION search_sap_iflow_openai(search_query TEXT, limit_count INTEGER DEFAULT 10)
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
    FROM sap_iflow_openai_embeddings c
    WHERE to_tsvector('english', c.chunk_text) @@ plainto_tsquery('english', search_query)
    ORDER BY rank DESC
    LIMIT limit_count;
END;
$$ LANGUAGE plpgsql;
"""
    
    with open("supabase_openai_schema.sql", "w") as f:
        f.write(schema_sql)
    
    print("✓ Created supabase_openai_schema.sql")

def main():
    """Main function"""
    try:
        result = create_openai_embeddings_tsv()
        
        if result:
            print(f"\n🎉 OpenAI embedding generation completed!")
            print(f"📁 Files created:")
            print(f"   - sap_iflow_openai_embeddings.tsv")
            print(f"   - supabase_openai_schema.sql")
            
            print(f"\n📊 Next steps:")
            print(f"1. Upload sap_iflow_openai_embeddings.tsv to Supabase")
            print(f"2. Run supabase_openai_schema.sql to create the table")
            print(f"3. Test vector similarity search")
            
            print(f"\n💡 Upload instructions:")
            print(f"1. Go to Supabase Dashboard → SQL Editor")
            print(f"2. Run the schema SQL to create table")
            print(f"3. Go to Table Editor → Import CSV")
            print(f"4. Upload the TSV file (set delimiter to Tab)")
        
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
    except Exception as e:
        print(f"❌ Error: {e}")
        raise

if __name__ == "__main__":
    main()
