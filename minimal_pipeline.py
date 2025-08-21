"""
Minimal SAP iFlow Embeddings Pipeline
Uses only standard library + basic dependencies
"""

import json
import csv
import time
import urllib.request
import urllib.parse
import logging
import os
from typing import List, Dict, Any, Optional

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class MinimalEmbeddingsPipeline:
    """Minimal pipeline using only standard library"""
    
    def __init__(self, tsv_file_path: str, openai_api_key: str):
        self.tsv_file_path = tsv_file_path
        self.openai_api_key = openai_api_key
        self.data = []
        
    def load_tsv_data(self) -> bool:
        """Load TSV data using csv module"""
        try:
            logger.info(f"Loading TSV data from: {self.tsv_file_path}")
            
            with open(self.tsv_file_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f, delimiter='\t')
                self.data = list(reader)
            
            logger.info(f"Loaded {len(self.data)} rows from TSV")
            
            # Check for required column
            if not self.data or 'chunk_text' not in self.data[0]:
                logger.error("Missing required column: chunk_text")
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error loading TSV data: {e}")
            return False
    
    def get_openai_embedding(self, text: str) -> Optional[List[float]]:
        """Get embedding from OpenAI API using urllib"""
        url = "https://api.openai.com/v1/embeddings"
        
        data = {
            "input": text,
            "model": "text-embedding-ada-002"
        }
        
        json_data = json.dumps(data).encode('utf-8')
        
        req = urllib.request.Request(url, data=json_data)
        req.add_header('Authorization', f'Bearer {self.openai_api_key}')
        req.add_header('Content-Type', 'application/json')
        
        try:
            with urllib.request.urlopen(req) as response:
                result = json.loads(response.read().decode('utf-8'))
                return result["data"][0]["embedding"]
        except Exception as e:
            logger.error(f"Error getting embedding: {e}")
            return None
    
    def generate_embeddings(self) -> List[Dict[str, Any]]:
        """Generate embeddings for all chunks"""
        results = []
        total = len(self.data)
        
        logger.info(f"Generating embeddings for {total} chunks...")
        
        for i, row in enumerate(self.data):
            chunk_text = row.get('chunk_text', '')
            chunk_id = row.get('chunk_id', f'chunk_{i}')
            
            if i % 10 == 0:
                logger.info(f"Processing {i+1}/{total}: {chunk_id}")
            
            embedding = self.get_openai_embedding(chunk_text)
            
            result = {
                'chunk_id': chunk_id,
                'chunk_text': chunk_text,
                'instruction': row.get('instruction', ''),
                'input_text': row.get('input_text', ''),
                'output': row.get('output', ''),
                'component_type': row.get('component_type', ''),
                'file_source': row.get('file_source', ''),
                'sap_systems': row.get('sap_systems', ''),
                'technologies': row.get('technologies', ''),
                'complexity_score': row.get('complexity_score', '1'),
                'chunk_length': str(len(chunk_text)),
                'has_code': row.get('has_code', 'false'),
                'has_xml': row.get('has_xml', 'false'),
                'has_properties': row.get('has_properties', 'false'),
                'is_configuration': row.get('is_configuration', 'false'),
                'is_integration': row.get('is_integration', 'false'),
                'has_error_handling': row.get('has_error_handling', 'false'),
                'embedding_model': 'openai_ada_002',
                'embedding_dimensions': '1536',
                'embedding_vector': json.dumps(embedding) if embedding else '[]',
                'metadata_json': row.get('metadata_json', '{}')
            }
            
            results.append(result)
            
            # Rate limiting
            time.sleep(0.5)
        
        logger.info(f"Generated embeddings for {len(results)} chunks")
        return results
    
    def save_embeddings_to_tsv(self, embeddings_data: List[Dict[str, Any]], output_file: str = "sap_iflow_embeddings_output.tsv") -> bool:
        """Save embeddings to TSV file"""
        try:
            logger.info(f"Saving embeddings to: {output_file}")
            
            if not embeddings_data:
                logger.error("No embeddings data to save")
                return False
            
            fieldnames = list(embeddings_data[0].keys())
            
            with open(output_file, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t')
                writer.writeheader()
                writer.writerows(embeddings_data)
            
            logger.info(f"Successfully saved {len(embeddings_data)} embeddings to {output_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error saving embeddings: {e}")
            return False
    
    def create_supabase_sql(self, embeddings_data: List[Dict[str, Any]], output_file: str = "insert_embeddings.sql") -> bool:
        """Create SQL file for Supabase insertion"""
        try:
            logger.info(f"Creating SQL file: {output_file}")
            
            sql_lines = [
                "-- Enable pgvector extension",
                "CREATE EXTENSION IF NOT EXISTS vector;",
                "",
                "-- Create table for embeddings",
                """CREATE TABLE IF NOT EXISTS sap_iflow_embeddings (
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
);""",
                "",
                "-- Create indexes",
                "CREATE INDEX IF NOT EXISTS idx_sap_iflow_chunk_id ON sap_iflow_embeddings (chunk_id);",
                "CREATE INDEX IF NOT EXISTS idx_sap_iflow_component_type ON sap_iflow_embeddings (component_type);",
                "CREATE INDEX IF NOT EXISTS idx_sap_iflow_embedding_cosine ON sap_iflow_embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);",
                "",
                "-- Insert embeddings data"
            ]
            
            # Add insert statements
            for row in embeddings_data:
                embedding_vector = row['embedding_vector']
                if embedding_vector and embedding_vector != '[]':
                    sql = f"""INSERT INTO sap_iflow_embeddings (
    chunk_id, chunk_text, instruction, input_text, output, component_type,
    file_source, sap_systems, technologies, complexity_score, chunk_length,
    has_code, has_xml, has_properties, is_configuration, is_integration,
    has_error_handling, embedding_model, embedding_dimensions, embedding, metadata_json
) VALUES (
    '{row['chunk_id'].replace("'", "''")}',
    '{row['chunk_text'].replace("'", "''")[:1000]}',
    '{row['instruction'].replace("'", "''")}',
    '{row['input_text'].replace("'", "''")}',
    '{row['output'].replace("'", "''")[:500]}',
    '{row['component_type']}',
    '{row['file_source']}',
    '{row['sap_systems']}',
    '{row['technologies']}',
    {row['complexity_score']},
    {row['chunk_length']},
    {row['has_code']},
    {row['has_xml']},
    {row['has_properties']},
    {row['is_configuration']},
    {row['is_integration']},
    {row['has_error_handling']},
    '{row['embedding_model']}',
    {row['embedding_dimensions']},
    '{embedding_vector}'::vector,
    '{row['metadata_json']}'::jsonb
) ON CONFLICT (chunk_id) DO UPDATE SET
    chunk_text = EXCLUDED.chunk_text,
    embedding = EXCLUDED.embedding,
    updated_at = NOW();"""
                    sql_lines.append(sql)
            
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(sql_lines))
            
            logger.info(f"SQL file created: {output_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error creating SQL file: {e}")
            return False
    
    def run_pipeline(self) -> bool:
        """Run the complete pipeline"""
        try:
            logger.info("Starting Minimal SAP iFlow Embeddings Pipeline")
            
            # Step 1: Load data
            if not self.load_tsv_data():
                return False
            
            # Step 2: Generate embeddings
            embeddings_data = self.generate_embeddings()
            
            if not embeddings_data:
                logger.error("No embeddings generated")
                return False
            
            # Step 3: Save to TSV
            if not self.save_embeddings_to_tsv(embeddings_data):
                return False
            
            # Step 4: Create SQL file
            if not self.create_supabase_sql(embeddings_data):
                return False
            
            logger.info("Pipeline completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            return False

def main():
    """Main function"""
    
    # Configuration
    TSV_FILE_PATH = "sap_iflow_chunks.tsv"
    OPENAI_API_KEY = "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"
    
    # Check if TSV file exists
    if not os.path.exists(TSV_FILE_PATH):
        print(f"Error: TSV file not found: {TSV_FILE_PATH}")
        return
    
    # Check API key
    if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("your_"):
        print("Error: Please set your OpenAI API key in the script")
        return
    
    print("Minimal SAP iFlow Embeddings Pipeline")
    print("Using OpenAI text-embedding-ada-002 (1536 dimensions)")
    print(f"Processing file: {TSV_FILE_PATH}")
    print("This will generate:")
    print("1. sap_iflow_embeddings_output.tsv - Embeddings in TSV format")
    print("2. insert_embeddings.sql - SQL file for Supabase insertion")
    
    # Initialize and run pipeline
    pipeline = MinimalEmbeddingsPipeline(TSV_FILE_PATH, OPENAI_API_KEY)
    success = pipeline.run_pipeline()
    
    if success:
        print("\nPipeline completed successfully!")
        print("\nFiles created:")
        print("- sap_iflow_embeddings_output.tsv")
        print("- insert_embeddings.sql")
        print("\nNext steps:")
        print("1. Upload the TSV to Supabase or")
        print("2. Run the SQL file in Supabase SQL Editor")
    else:
        print("\nPipeline failed. Check logs for details.")

if __name__ == "__main__":
    main()
