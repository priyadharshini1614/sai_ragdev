"""
Test script to check if all dependencies are available
Run this before running the main pipeline
"""

def test_dependencies():
    """Test if all required dependencies are available"""
    
    print("Testing dependencies for SAP iFlow Embeddings Pipeline...")
    print("=" * 60)
    
    # Core dependencies
    try:
        import pandas as pd
        print("✓ pandas available")
    except ImportError:
        print("✗ pandas not available - install with: pip install pandas")
    
    try:
        import numpy as np
        print("✓ numpy available")
    except ImportError:
        print("✗ numpy not available - install with: pip install numpy")
    
    try:
        import tqdm
        print("✓ tqdm available")
    except ImportError:
        print("✗ tqdm not available - install with: pip install tqdm")
    
    try:
        import psycopg2
        print("✓ psycopg2 available")
    except ImportError:
        print("✗ psycopg2 not available - install with: pip install psycopg2-binary")
    
    try:
        from dotenv import load_dotenv
        print("✓ python-dotenv available")
    except ImportError:
        print("✗ python-dotenv not available - install with: pip install python-dotenv")
    
    # AI/ML dependencies
    print("\nAI/ML Dependencies:")
    print("-" * 30)
    
    try:
        import torch
        print(f"✓ torch available (version: {torch.__version__})")
    except ImportError:
        print("✗ torch not available - install with: pip install torch")
    
    try:
        import transformers
        print(f"✓ transformers available (version: {transformers.__version__})")
    except ImportError:
        print("✗ transformers not available - install with: pip install transformers")
    
    try:
        import sentence_transformers
        print(f"✓ sentence-transformers available (version: {sentence_transformers.__version__})")
    except ImportError:
        print("✗ sentence-transformers not available - install with: pip install sentence-transformers")
    
    try:
        import openai
        print(f"✓ openai available (version: {openai.__version__})")
    except ImportError:
        print("✗ openai not available - install with: pip install openai")
    
    print("\n" + "=" * 60)
    print("If any dependencies are missing, install them with:")
    print("pip install -r requirements_embeddings.txt")

if __name__ == "__main__":
    test_dependencies()
