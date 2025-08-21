"""
Minimal OpenAI embeddings generator for SAP iFlow chunks
Uses only Python standard library - no external dependencies
"""
import json
import csv
import re
import time
import urllib.request
import urllib.parse
from pathlib import Path
from typing import List, Dict, Any

# Configuration
OPENAI_API_KEY = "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"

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

def load_json_data(file_path: str) -> List[Dict]:
    """Load data from JSON file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Handle different JSON formats
        if 'samples' in data:
            return data['samples']
        elif 'data' in data:
            return data['data']
        elif isinstance(data, dict) and 'instruction' in data:
            # Unsloth format
            instructions = data['instruction']
            inputs = data.get('input', [''] * len(instructions))
            outputs = data.get('output', [''] * len(instructions))
            
            samples = []
            for i, (instruction, input_text, output) in enumerate(zip(instructions, inputs, outputs)):
                samples.append({
                    'instruction': instruction,
                    'input': input_text,
                    'output': output
                })
            return samples
        elif isinstance(data, list):
            return data
        else:
            return []
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return []

def load_all_data() -> List[Dict]:
    """Load all available SAP iFlow data"""
    all_samples = []
    
    # Check for data files
    data_files = [
        "sap_iflow_alpaca_20250818_210539.json",
        "sap_iflow_hf_dataset_20250818_210539.json", 
        "chunked_data/sap_iflow_alpaca_20250818_210539.json",
        "chunked_data/sap_iflow_hf_dataset_20250818_210539.json",
        "chunked_data/sap_iflow_unsloth_20250818_210539.json"
    ]
    
    for file_path in data_files:
        if Path(file_path).exists():
            print(f"Loading {file_path}...")
            samples = load_json_data(file_path)
            all_samples.extend(samples)
            print(f"  Loaded {len(samples)} samples")
    
    # Remove duplicates based on instruction + input
    seen = set()
    unique_samples = []
    
    for sample in all_samples:
        key = f"{sample.get('instruction', '')}{sample.get('input', '')}"
        if key not in seen:
            seen.add(key)
            unique_samples.append(sample)
    
    print(f"Total unique samples: {len(unique_samples)}")
    return unique_samples

def get_openai_embedding(text: str, api_key: str) -> List[float]:
    """Get embedding from OpenAI API using urllib"""
    
    url = "https://api.openai.com/v1/embeddings"
    
    data = {
        "input": text,
        "model": "text-embedding-ada-002"
    }
    
    json_data = json.dumps(data).encode('utf-8')
    
    req = urllib.request.Request(url, data=json_data)
    req.add_header('Authorization', f'Bearer {api_key}')
    req.add_header('Content-Type', 'application/json')
    
    try:
        with urllib.request.urlopen(req) as response:
            result = json.loads(response.read().decode('utf-8'))
            return result["data"][0]["embedding"]
    except Exception as e:
        print(f"Error getting embedding: {e}")
        return [0.0] * 1536  # Return zero vector on error

def generate_embeddings_simple(texts: List[str], api_key: str) -> List[List[float]]:
    """Generate embeddings one by one (simple approach)"""
    
    embeddings = []
    total = len(texts)
    
    for i, text in enumerate(texts):
        print(f"Processing {i+1}/{total}: {text[:50]}...")
        
        embedding = get_openai_embedding(text, api_key)
        embeddings.append(embedding)
        
        # Rate limiting
        time.sleep(1)
        
        if (i + 1) % 10 == 0:
            print(f"Completed {i+1}/{total} embeddings")
    
    return embeddings

def vector_to_string(vector: List[float]) -> str:
    """Convert vector to string format for TSV"""
    return json.dumps(vector, separators=(',', ':'))

def write_tsv_file(data: List[Dict], filename: str):
    """Write data to TSV file using csv module"""
    
    if not data:
        return
    
    fieldnames = list(data[0].keys())
    
    with open(filename, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter='\t', 
                               quoting=csv.QUOTE_MINIMAL, escapechar='\\')
        writer.writeheader()
        writer.writerows(data)

def main():
    """Main function"""
    print("=== SAP iFlow OpenAI Embeddings Generator (Minimal) ===\n")
    
    # Check API key
    if not OPENAI_API_KEY or OPENAI_API_KEY == "your_openai_key":
        print("❌ Please set your OpenAI API key in the script!")
        return
    
    print("✓ OpenAI API key found")
    
    # Load data
    print("📁 Loading SAP iFlow data...")
    samples = load_all_data()
    
    if not samples:
        print("❌ No data found. Please check your JSON files.")
        return
    
    print(f"✓ Loaded {len(samples)} unique samples")
    
    # Process chunks
    chunks = []
    texts = []
    
    for i, sample in enumerate(samples):
        instruction = sample.get('instruction', '')
        input_text = sample.get('input', '')
        output = sample.get('output', '')
        
        component_type = detect_component_type(instruction, input_text, output)
        chunk_text = create_chunk_text(instruction, input_text, output)
        
        chunk = {
            'chunk_id': f"sap_iflow_{i:06d}_openai",
            'instruction': instruction,
            'input_text': input_text,
            'output': output,
            'component_type': component_type,
            'chunk_text': chunk_text
        }
        
        chunks.append(chunk)
        texts.append(chunk_text)
    
    print(f"📝 Prepared {len(texts)} texts for embedding")
    
    # Generate embeddings
    print("🤖 Generating OpenAI embeddings...")
    print("⏱️  This will take several minutes (1 second per text for rate limiting)...")
    
    start_time = time.time()
    
    try:
        embeddings = generate_embeddings_simple(texts, OPENAI_API_KEY)
        
        end_time = time.time()
        processing_time = end_time - start_time
        
        print(f"✓ Generated {len(embeddings)} embeddings")
        print(f"  Processing time: {processing_time:.2f}s")
        print(f"  Speed: {len(texts) / processing_time:.1f} texts/sec")
        print(f"  Dimensions: 1536 (OpenAI ada-002)")
        print(f"  Estimated cost: ${len(chunks) * 0.0001:.4f} USD")
        
    except Exception as e:
        print(f"❌ Error generating embeddings: {e}")
        return
    
    # Create TSV data
    print("📊 Creating TSV file...")
    
    tsv_data = []
    
    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i+1}/{len(chunks)}")
        
        # Extract metadata
        sap_systems = extract_sap_systems(f"{chunk['instruction']} {chunk['input_text']}")
        technologies = extract_technologies(f"{chunk['instruction']} {chunk['input_text']} {chunk['output']}")
        
        # Calculate complexity score
        complexity_score = 1
        if len(chunk['output']) > 1000:
            complexity_score += 1
        if 'groovy' in chunk['chunk_text'].lower():
            complexity_score += 1
        if any(tech in technologies.lower() for tech in ['soap', 'rest', 'odata']):
            complexity_score += 1
        
        # Create metadata JSON
        metadata = {
            "has_code": any(keyword in chunk['chunk_text'].lower() for keyword in ['groovy', 'script', 'function', 'import']),
            "has_xml": any(keyword in chunk['chunk_text'].lower() for keyword in ['xml', 'xmlns', 'projectdescription']),
            "has_properties": 'properties' in chunk['chunk_text'].lower(),
            "is_configuration": any(keyword in chunk['chunk_text'].lower() for keyword in ['config', 'parameter', 'setting']),
            "is_integration": any(keyword in chunk['chunk_text'].lower() for keyword in ['integration', 'iflow', 'bpmn']),
            "sap_systems": sap_systems.split(',') if sap_systems else [],
            "technologies": technologies.split(',') if technologies else [],
            "complexity_score": complexity_score,
            "chunk_length": len(chunk['chunk_text']),
            "has_error_handling": 'error' in chunk['chunk_text'].lower() or 'exception' in chunk['chunk_text'].lower(),
            "embedding_model": "openai_ada_002",
            "embedding_dimensions": 1536
        }
        
        # Convert embedding to string
        embedding_vector = vector_to_string(embeddings[i])
        
        row = {
            'chunk_id': chunk['chunk_id'],
            'chunk_text': chunk['chunk_text'],
            'instruction': clean_text_for_tsv(chunk['instruction']),
            'input_text': clean_text_for_tsv(chunk['input_text']),
            'output': clean_text_for_tsv(chunk['output'])[:1000] + ("..." if len(chunk['output']) > 1000 else ""),
            'component_type': chunk['component_type'],
            'file_source': 'training_data',
            'sap_systems': sap_systems,
            'technologies': technologies,
            'complexity_score': complexity_score,
            'chunk_length': len(chunk['chunk_text']),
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
    
    # Write TSV file
    output_file = "sap_iflow_openai_embeddings.tsv"
    write_tsv_file(tsv_data, output_file)
    
    print(f"✓ Exported {len(tsv_data)} embedded chunks to {output_file}")
    
    # Print summary
    print(f"\n=== Generation Summary ===")
    print(f"Total chunks processed: {len(chunks)}")
    print(f"Embedding model: OpenAI text-embedding-ada-002")
    print(f"Dimensions: 1536")
    print(f"Processing time: {processing_time:.2f}s")
    
    # Component type distribution
    component_counts = {}
    for row in tsv_data:
        comp_type = row['component_type']
        component_counts[comp_type] = component_counts.get(comp_type, 0) + 1
    
    print(f"Component types: {component_counts}")
    
    print(f"\n🎉 Embedding generation completed!")
    print(f"📁 File created: {output_file}")
    print(f"\n📊 Next steps:")
    print(f"1. Upload {output_file} to Supabase")
    print(f"2. Create table with vector column (1536 dimensions)")
    print(f"3. Test similarity search")

if __name__ == "__main__":
    main()
