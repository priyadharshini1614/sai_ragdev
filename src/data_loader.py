"""
Data loading and preprocessing module for SAP iFlow chunks
"""
import json
import re
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
import pandas as pd
from dataclasses import dataclass

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class SAP_iFlow_Chunk:
    """Data class for SAP iFlow chunks"""
    chunk_id: str
    instruction: str
    input_text: str
    output: str
    component_type: str
    file_source: str
    chunk_text: str
    metadata: Dict[str, Any]

class SAP_iFlow_DataLoader:
    """Data loader for SAP iFlow training data"""
    
    def __init__(self, data_path: str = "."):
        self.data_path = Path(data_path)
        self.chunks: List[SAP_iFlow_Chunk] = []
        
    def load_alpaca_format(self, file_path: str) -> List[Dict[str, Any]]:
        """Load data from Alpaca format JSON file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if 'samples' in data:
                logger.info(f"Loaded {len(data['samples'])} samples from {file_path}")
                return data['samples']
            else:
                logger.warning(f"No 'samples' key found in {file_path}")
                return []
                
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return []
    
    def load_hf_format(self, file_path: str) -> List[Dict[str, Any]]:
        """Load data from HuggingFace format JSON file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if 'data' in data:
                logger.info(f"Loaded {len(data['data'])} samples from {file_path}")
                return data['data']
            else:
                logger.warning(f"No 'data' key found in {file_path}")
                return []
                
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return []
    
    def load_unsloth_format(self, file_path: str) -> List[Dict[str, Any]]:
        """Load data from Unsloth format JSON file"""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Convert Unsloth format to standard format
            samples = []
            if 'instruction' in data and 'input' in data and 'output' in data:
                instructions = data['instruction']
                inputs = data['input'] 
                outputs = data['output']
                
                for i, (instruction, input_text, output) in enumerate(zip(instructions, inputs, outputs)):
                    samples.append({
                        'instruction': instruction,
                        'input': input_text,
                        'output': output
                    })
                
                logger.info(f"Converted {len(samples)} samples from Unsloth format in {file_path}")
                return samples
            else:
                logger.warning(f"Invalid Unsloth format in {file_path}")
                return []
                
        except Exception as e:
            logger.error(f"Error loading {file_path}: {e}")
            return []
    
    def detect_component_type(self, instruction: str, input_text: str, output: str) -> str:
        """Detect SAP iFlow component type based on content"""
        content = f"{instruction} {input_text} {output}".lower()
        
        # Define component type patterns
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
    
    def clean_text(self, text: str) -> str:
        """Clean and normalize text content"""
        if not text:
            return ""
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters that might interfere with embeddings
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\xff]', '', text)
        
        # Normalize quotes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        
        return text.strip()
    
    def create_chunk_text(self, instruction: str, input_text: str, output: str) -> str:
        """Create combined chunk text for embedding"""
        # Combine instruction, input, and output with clear separators
        chunk_parts = []
        
        if instruction:
            chunk_parts.append(f"INSTRUCTION: {self.clean_text(instruction)}")
        
        if input_text:
            chunk_parts.append(f"CONTEXT: {self.clean_text(input_text)}")
        
        if output:
            # Truncate very long outputs (like binary data)
            clean_output = self.clean_text(output)
            if len(clean_output) > 1000:
                clean_output = clean_output[:1000] + "... [truncated]"
            chunk_parts.append(f"OUTPUT: {clean_output}")
        
        return " | ".join(chunk_parts)
    
    def extract_metadata(self, instruction: str, input_text: str, output: str) -> Dict[str, Any]:
        """Extract metadata from chunk content"""
        content = f"{instruction} {input_text}".lower()
        
        metadata = {
            'has_code': any(keyword in content for keyword in ['groovy', 'script', 'function', 'import']),
            'has_xml': any(keyword in content for keyword in ['xml', 'xmlns', 'projectdescription']),
            'has_properties': 'properties' in content,
            'is_configuration': any(keyword in content for keyword in ['config', 'parameter', 'setting']),
            'is_integration': any(keyword in content for keyword in ['integration', 'iflow', 'bpmn']),
            'sap_systems': [],
            'technologies': []
        }
        
        # Extract SAP systems mentioned
        sap_systems = ['s4hana', 's/4hana', 'sap erp', 'ariba', 'successfactors', 'concur']
        for system in sap_systems:
            if system in content:
                metadata['sap_systems'].append(system)
        
        # Extract technologies mentioned
        technologies = ['soap', 'rest', 'idoc', 'odata', 'json', 'xml', 'groovy', 'bpmn']
        for tech in technologies:
            if tech in content:
                metadata['technologies'].append(tech)
        
        return metadata

    def process_all_files(self) -> List[SAP_iFlow_Chunk]:
        """Process all available SAP iFlow data files"""
        all_samples = []

        # Define file patterns and their loaders
        file_patterns = [
            ("*alpaca*.json", self.load_alpaca_format),
            ("*hf_dataset*.json", self.load_hf_format),
            ("*unsloth*.json", self.load_unsloth_format)
        ]

        for pattern, loader_func in file_patterns:
            files = list(self.data_path.glob(pattern))
            for file_path in files:
                logger.info(f"Processing {file_path}")
                samples = loader_func(str(file_path))
                all_samples.extend(samples)

        # Also check chunked_data directory
        chunked_dir = self.data_path / "chunked_data"
        if chunked_dir.exists():
            for pattern, loader_func in file_patterns:
                files = list(chunked_dir.glob(pattern))
                for file_path in files:
                    logger.info(f"Processing {file_path}")
                    samples = loader_func(str(file_path))
                    all_samples.extend(samples)

        # Convert to SAP_iFlow_Chunk objects
        chunks = []
        for i, sample in enumerate(all_samples):
            instruction = sample.get('instruction', '')
            input_text = sample.get('input', '')
            output = sample.get('output', '')

            component_type = self.detect_component_type(instruction, input_text, output)
            chunk_text = self.create_chunk_text(instruction, input_text, output)
            metadata = self.extract_metadata(instruction, input_text, output)

            chunk = SAP_iFlow_Chunk(
                chunk_id=f"sap_iflow_{i:06d}",
                instruction=instruction,
                input_text=input_text,
                output=output,
                component_type=component_type,
                file_source="training_data",
                chunk_text=chunk_text,
                metadata=metadata
            )
            chunks.append(chunk)

        self.chunks = chunks
        logger.info(f"Processed {len(chunks)} total chunks")
        return chunks

    def get_chunks_by_type(self, component_type: str) -> List[SAP_iFlow_Chunk]:
        """Get chunks filtered by component type"""
        return [chunk for chunk in self.chunks if chunk.component_type == component_type]

    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the loaded data"""
        if not self.chunks:
            return {"error": "No chunks loaded"}

        component_counts = {}
        for chunk in self.chunks:
            component_counts[chunk.component_type] = component_counts.get(chunk.component_type, 0) + 1

        avg_chunk_length = sum(len(chunk.chunk_text) for chunk in self.chunks) / len(self.chunks)

        return {
            "total_chunks": len(self.chunks),
            "component_types": component_counts,
            "average_chunk_length": avg_chunk_length,
            "max_chunk_length": max(len(chunk.chunk_text) for chunk in self.chunks),
            "min_chunk_length": min(len(chunk.chunk_text) for chunk in self.chunks)
        }

    def export_to_dataframe(self) -> pd.DataFrame:
        """Export chunks to pandas DataFrame for analysis"""
        data = []
        for chunk in self.chunks:
            data.append({
                'chunk_id': chunk.chunk_id,
                'instruction': chunk.instruction,
                'input_text': chunk.input_text,
                'output': chunk.output,
                'component_type': chunk.component_type,
                'file_source': chunk.file_source,
                'chunk_text': chunk.chunk_text,
                'chunk_length': len(chunk.chunk_text),
                'has_code': chunk.metadata.get('has_code', False),
                'has_xml': chunk.metadata.get('has_xml', False),
                'sap_systems': ','.join(chunk.metadata.get('sap_systems', [])),
                'technologies': ','.join(chunk.metadata.get('technologies', []))
            })

        return pd.DataFrame(data)
