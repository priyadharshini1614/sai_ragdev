"""
Prepare SAP iFlow data for embeddings - creates TSV with placeholder for embeddings
You can then add embeddings using external tools or APIs
"""
import json
import csv
import re
from pathlib import Path

def clean_text_for_tsv(text):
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

def detect_component_type(instruction, input_text, output):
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

def extract_sap_systems(text):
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

def extract_technologies(text):
    """Extract technologies mentioned in text"""
    text_lower = text.lower()
    technologies = []
    
    tech_patterns = ['soap', 'rest', 'idoc', 'odata', 'json', 'xml', 'groovy', 'bpmn', 'http', 'https']
    
    for tech in tech_patterns:
        if tech in text_lower:
            technologies.append(tech.upper())
    
    return ','.join(list(set(technologies)))

def create_chunk_text(instruction, input_text, output):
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

def load_json_data(file_path):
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

def load_all_data():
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

def write_tsv_file(data, filename):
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
    print("=== SAP iFlow Data Preparation for Embeddings ===\n")
    
    # Load data
    print("📁 Loading SAP iFlow data...")
    samples = load_all_data()
    
    if not samples:
        print("❌ No data found. Please check your JSON files.")
        return
    
    print(f"✓ Loaded {len(samples)} unique samples")
    
    # Process chunks
    chunks = []
    
    for i, sample in enumerate(samples):
        instruction = sample.get('instruction', '')
        input_text = sample.get('input', '')
        output = sample.get('output', '')
        
        component_type = detect_component_type(instruction, input_text, output)
        chunk_text = create_chunk_text(instruction, input_text, output)
        
        # Extract metadata
        sap_systems = extract_sap_systems(f"{instruction} {input_text}")
        technologies = extract_technologies(f"{instruction} {input_text} {output}")
        
        # Calculate complexity score
        complexity_score = 1
        if len(output) > 1000:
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
            'instruction': clean_text_for_tsv(instruction),
            'input_text': clean_text_for_tsv(input_text),
            'output': clean_text_for_tsv(output)[:1000] + ("..." if len(output) > 1000 else ""),
            'component_type': component_type,
            'file_source': 'training_data',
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
            'embedding_placeholder': 'EMBEDDING_GOES_HERE',  # Placeholder for embeddings
            'metadata_json': json.dumps(metadata, separators=(',', ':'))
        }
        
        chunks.append(row)
    
    # Write TSV file
    output_file = "sap_iflow_prepared_for_embeddings.tsv"
    write_tsv_file(chunks, output_file)
    
    print(f"✓ Exported {len(chunks)} chunks to {output_file}")
    
    # Create a simple text file with just the chunk texts for easy embedding
    text_file = "sap_iflow_texts_for_embedding.txt"
    with open(text_file, 'w', encoding='utf-8') as f:
        for i, chunk in enumerate(chunks):
            f.write(f"CHUNK_{i:06d}: {chunk['chunk_text']}\n")
    
    print(f"✓ Created {text_file} with texts for embedding")
    
    # Print summary
    print(f"\n=== Preparation Summary ===")
    print(f"Total chunks processed: {len(chunks)}")
    
    # Component type distribution
    component_counts = {}
    for row in chunks:
        comp_type = row['component_type']
        component_counts[comp_type] = component_counts.get(comp_type, 0) + 1
    
    print(f"Component types: {component_counts}")
    
    # SAP systems distribution
    sap_systems_all = []
    for row in chunks:
        if row['sap_systems']:
            sap_systems_all.extend(row['sap_systems'].split(','))
    
    sap_counts = {}
    for system in sap_systems_all:
        sap_counts[system] = sap_counts.get(system, 0) + 1
    
    print(f"SAP Systems: {sap_counts}")
    
    # Technologies distribution
    tech_all = []
    for row in chunks:
        if row['technologies']:
            tech_all.extend(row['technologies'].split(','))
    
    tech_counts = {}
    for tech in tech_all:
        tech_counts[tech] = tech_counts.get(tech, 0) + 1
    
    print(f"Technologies: {tech_counts}")
    
    print(f"\n🎉 Data preparation completed!")
    print(f"📁 Files created:")
    print(f"   - {output_file} (structured data with embedding placeholder)")
    print(f"   - {text_file} (just the texts for embedding)")
    
    print(f"\n📊 Next steps:")
    print(f"1. Use the text file to generate embeddings with your preferred tool")
    print(f"2. Replace 'EMBEDDING_GOES_HERE' in the TSV with actual embeddings")
    print(f"3. Upload to Supabase")
    
    print(f"\n💡 Embedding options:")
    print(f"   - OpenAI API: Use {text_file} with OpenAI embeddings API")
    print(f"   - Hugging Face: Use sentence-transformers locally")
    print(f"   - Cohere: Use Cohere embeddings API")
    print(f"   - Google: Use Google embeddings API")

if __name__ == "__main__":
    main()
