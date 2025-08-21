"""
Generate vector embeddings for SAP iFlow chunks and export to TSV
"""
import json
import csv
import re
import sys
import time
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Tuple
import pandas as pd
from tqdm import tqdm

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data_loader import SAP_iFlow_DataLoader
from src.embeddings import EmbeddingGenerator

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

def vector_to_string(vector: np.ndarray) -> str:
    """Convert numpy vector to string format for TSV"""
    # Convert to list and then to JSON string
    vector_list = vector.tolist()
    return json.dumps(vector_list, separators=(',', ':'))

def generate_embeddings_with_models(chunks: List, models_config: Dict[str, str]) -> Dict[str, Any]:
    """Generate embeddings using multiple models"""
    
    print("🤖 Initializing embedding models...")
    embedding_generator = EmbeddingGenerator()
    
    # Initialize selected models
    for model_key, model_name in models_config.items():
        try:
            if model_key == "mini_lm":
                model = embedding_generator.SentenceTransformerModel(model_name)
            elif model_key == "mpnet":
                model = embedding_generator.SentenceTransformerModel(model_name)
            elif model_key == "codebert":
                model = embedding_generator.CodeBERTModel(model_name)
            elif model_key == "openai":
                model = embedding_generator.OpenAIEmbeddingModel(model_name)
            else:
                model = embedding_generator.SentenceTransformerModel(model_name)
            
            embedding_generator.add_model(model_key, model)
            print(f"✓ Loaded {model_key}: {model_name} (dimensions: {model.dimensions})")
            
        except Exception as e:
            print(f"❌ Failed to load {model_key}: {e}")
            continue
    
    if not embedding_generator.models:
        raise Exception("No embedding models loaded successfully!")
    
    # Prepare texts for embedding
    texts = [chunk.chunk_text for chunk in chunks]
    print(f"📝 Prepared {len(texts)} texts for embedding generation")
    
    # Generate embeddings for each model
    results = {}
    
    for model_key in embedding_generator.models.keys():
        print(f"\n🔄 Generating embeddings with {model_key}...")
        
        try:
            start_time = time.time()
            embeddings, benchmark = embedding_generator.generate_embeddings(texts, model_key)
            end_time = time.time()
            
            results[model_key] = {
                'embeddings': embeddings,
                'benchmark': benchmark,
                'processing_time': end_time - start_time,
                'dimensions': embeddings.shape[1] if len(embeddings.shape) > 1 else len(embeddings[0])
            }
            
            print(f"✓ Generated {len(embeddings)} embeddings")
            print(f"  Dimensions: {results[model_key]['dimensions']}")
            print(f"  Processing time: {results[model_key]['processing_time']:.2f}s")
            print(f"  Speed: {len(texts) / results[model_key]['processing_time']:.1f} texts/sec")
            
        except Exception as e:
            print(f"❌ Error generating embeddings with {model_key}: {e}")
            continue
    
    return results

def create_embeddings_tsv(output_file: str = "sap_iflow_embeddings.tsv", 
                         models_config: Dict[str, str] = None):
    """Create TSV file with embeddings"""
    
    if models_config is None:
        models_config = {
            "mini_lm": "sentence-transformers/all-MiniLM-L6-v2",
            "mpnet": "sentence-transformers/all-mpnet-base-v2"
        }
    
    print("=== SAP iFlow Embeddings Generation ===\n")
    
    # Load data
    print("📁 Loading SAP iFlow data...")
    data_loader = SAP_iFlow_DataLoader()
    chunks = data_loader.process_all_files()
    
    if not chunks:
        print("❌ No data found. Please check your JSON files.")
        return
    
    print(f"✓ Loaded {len(chunks)} chunks")
    
    # Generate embeddings
    embedding_results = generate_embeddings_with_models(chunks, models_config)
    
    if not embedding_results:
        print("❌ No embeddings generated successfully!")
        return
    
    # Create TSV data for each model
    for model_key, result in embedding_results.items():
        model_output_file = output_file.replace('.tsv', f'_{model_key}.tsv')
        
        print(f"\n📊 Creating TSV for {model_key}...")
        
        embeddings = result['embeddings']
        dimensions = result['dimensions']
        
        tsv_data = []
        
        for i, chunk in enumerate(tqdm(chunks, desc=f"Processing {model_key}")):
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
                "embedding_model": model_key,
                "embedding_dimensions": dimensions
            }
            
            # Convert embedding to string
            embedding_vector = vector_to_string(embeddings[i])
            
            row = {
                'chunk_id': f"sap_iflow_{i:06d}_{model_key}",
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
                'embedding_model': model_key,
                'embedding_dimensions': dimensions,
                'embedding_vector': embedding_vector,
                'metadata_json': json.dumps(metadata, separators=(',', ':'))
            }
            
            tsv_data.append(row)
        
        # Create DataFrame and export to TSV
        df = pd.DataFrame(tsv_data)
        df.to_csv(model_output_file, sep='\t', index=False, quoting=csv.QUOTE_MINIMAL, escapechar='\\')
        
        print(f"✓ Exported {len(tsv_data)} embedded chunks to {model_output_file}")
        print(f"  Model: {model_key}")
        print(f"  Dimensions: {dimensions}")
        print(f"  File size: ~{len(df) * dimensions * 4 / 1024 / 1024:.1f} MB (estimated)")
    
    # Print summary
    print(f"\n=== Generation Summary ===")
    print(f"Total chunks processed: {len(chunks)}")
    print(f"Models used: {list(embedding_results.keys())}")
    
    for model_key, result in embedding_results.items():
        print(f"\n{model_key}:")
        print(f"  Dimensions: {result['dimensions']}")
        print(f"  Processing time: {result['processing_time']:.2f}s")
        print(f"  Speed: {len(chunks) / result['processing_time']:.1f} texts/sec")
    
    return embedding_results

def create_vector_schema(models_info: Dict[str, int]):
    """Create SQL schema for vector embeddings"""
    
    schemas = {}
    
    for model_key, dimensions in models_info.items():
        schema_sql = f"""
-- Create table for SAP iFlow chunks with {model_key} embeddings ({dimensions}D)
CREATE TABLE IF NOT EXISTS sap_iflow_embeddings_{model_key} (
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
    embedding_model VARCHAR(100) DEFAULT '{model_key}',
    embedding_dimensions INTEGER DEFAULT {dimensions},
    embedding_vector VECTOR({dimensions}),
    metadata_json JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create indexes for {model_key} embeddings
CREATE INDEX IF NOT EXISTS idx_sap_iflow_{model_key}_chunk_id ON sap_iflow_embeddings_{model_key} (chunk_id);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_{model_key}_component_type ON sap_iflow_embeddings_{model_key} (component_type);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_{model_key}_embedding_cosine ON sap_iflow_embeddings_{model_key} 
    USING ivfflat (embedding_vector vector_cosine_ops) WITH (lists = 100);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_{model_key}_embedding_ip ON sap_iflow_embeddings_{model_key} 
    USING ivfflat (embedding_vector vector_ip_ops) WITH (lists = 100);
CREATE INDEX IF NOT EXISTS idx_sap_iflow_{model_key}_metadata_gin ON sap_iflow_embeddings_{model_key} USING gin (metadata_json);

-- Create similarity search function for {model_key}
CREATE OR REPLACE FUNCTION search_similar_{model_key}(
    query_embedding VECTOR({dimensions}),
    similarity_threshold FLOAT DEFAULT 0.7,
    result_limit INTEGER DEFAULT 10
)
RETURNS TABLE (
    chunk_id VARCHAR,
    chunk_text TEXT,
    component_type VARCHAR,
    similarity_score FLOAT
) AS $$
BEGIN
    RETURN QUERY
    SELECT 
        e.chunk_id,
        e.chunk_text,
        e.component_type,
        1 - (e.embedding_vector <=> query_embedding) as similarity_score
    FROM sap_iflow_embeddings_{model_key} e
    WHERE 1 - (e.embedding_vector <=> query_embedding) >= similarity_threshold
    ORDER BY e.embedding_vector <=> query_embedding
    LIMIT result_limit;
END;
$$ LANGUAGE plpgsql;
"""
        
        schemas[model_key] = schema_sql
        
        # Write individual schema file
        with open(f"supabase_schema_{model_key}.sql", "w") as f:
            f.write(schema_sql)
    
    # Write combined schema
    combined_schema = "-- Enable pgvector extension\nCREATE EXTENSION IF NOT EXISTS vector;\n\n"
    combined_schema += "\n\n".join(schemas.values())
    
    with open("supabase_vector_schema.sql", "w") as f:
        f.write(combined_schema)
    
    print(f"✓ Created vector schemas for {len(schemas)} models")
    return schemas

def main():
    """Main function"""
    print("Choose embedding models to generate:")
    print("1. Fast (MiniLM only) - 384 dimensions")
    print("2. Balanced (MiniLM + MPNet) - 384 + 768 dimensions") 
    print("3. Code-focused (MiniLM + CodeBERT) - 384 + 768 dimensions")
    print("4. High-quality (MPNet + CodeBERT) - 768 + 768 dimensions")
    print("5. All models (MiniLM + MPNet + CodeBERT) - 384 + 768 + 768 dimensions")
    
    try:
        choice = input("\nEnter your choice (1-5): ").strip()
        
        models_config = {}
        
        if choice == "1":
            models_config = {
                "mini_lm": "sentence-transformers/all-MiniLM-L6-v2"
            }
        elif choice == "2":
            models_config = {
                "mini_lm": "sentence-transformers/all-MiniLM-L6-v2",
                "mpnet": "sentence-transformers/all-mpnet-base-v2"
            }
        elif choice == "3":
            models_config = {
                "mini_lm": "sentence-transformers/all-MiniLM-L6-v2",
                "codebert": "microsoft/codebert-base"
            }
        elif choice == "4":
            models_config = {
                "mpnet": "sentence-transformers/all-mpnet-base-v2",
                "codebert": "microsoft/codebert-base"
            }
        elif choice == "5":
            models_config = {
                "mini_lm": "sentence-transformers/all-MiniLM-L6-v2",
                "mpnet": "sentence-transformers/all-mpnet-base-v2",
                "codebert": "microsoft/codebert-base"
            }
        else:
            print("Invalid choice. Using default (MiniLM + MPNet)")
            models_config = {
                "mini_lm": "sentence-transformers/all-MiniLM-L6-v2",
                "mpnet": "sentence-transformers/all-mpnet-base-v2"
            }
        
        print(f"\n🚀 Selected models: {list(models_config.keys())}")
        
        # Generate embeddings
        embedding_results = create_embeddings_tsv(models_config=models_config)
        
        if embedding_results:
            # Create schemas
            models_info = {k: v['dimensions'] for k, v in embedding_results.items()}
            create_vector_schema(models_info)
            
            print(f"\n🎉 Embedding generation completed!")
            print(f"📁 Files created:")
            for model_key in embedding_results.keys():
                print(f"   - sap_iflow_embeddings_{model_key}.tsv")
                print(f"   - supabase_schema_{model_key}.sql")
            print(f"   - supabase_vector_schema.sql (combined)")
            
            print(f"\n📊 Next steps:")
            print(f"1. Upload the TSV files to Supabase")
            print(f"2. Run the SQL schemas to create tables")
            print(f"3. Test vector similarity search")
        
    except KeyboardInterrupt:
        print("\nOperation cancelled by user.")
    except Exception as e:
        print(f"❌ Error: {e}")
        raise

if __name__ == "__main__":
    main()
