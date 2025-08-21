"""
Check embedding generation progress
"""
import os
import time

def check_progress():
    """Check the current status of embedding generation"""
    
    print("=== SAP iFlow Embeddings Progress Check ===")
    
    # Check if input file exists
    if os.path.exists("sap_iflow_chunks.tsv"):
        print("✓ Input file: sap_iflow_chunks.tsv exists")
    else:
        print("❌ Input file: sap_iflow_chunks.tsv missing")
        return
    
    # Check if output files exist
    output_tsv = "sap_iflow_embeddings_output.tsv"
    output_sql = "insert_embeddings.sql"
    
    if os.path.exists(output_tsv):
        size = os.path.getsize(output_tsv)
        print(f"✓ Output TSV: {output_tsv} exists ({size:,} bytes)")
        
        # Try to count lines to estimate progress
        try:
            with open(output_tsv, 'r', encoding='utf-8') as f:
                lines = sum(1 for _ in f)
            print(f"  Lines in output: {lines}")
            if lines > 1:  # Header + data
                progress = ((lines - 1) / 426) * 100
                print(f"  Estimated progress: {progress:.1f}%")
        except:
            print("  Could not read file (might be in use)")
    else:
        print(f"⏳ Output TSV: {output_tsv} not created yet")
    
    if os.path.exists(output_sql):
        size = os.path.getsize(output_sql)
        print(f"✓ Output SQL: {output_sql} exists ({size:,} bytes)")
    else:
        print(f"⏳ Output SQL: {output_sql} not created yet")
    
    # Check if process might be running
    print("\n=== Process Status ===")
    print("If you see log messages in your other terminal, the process is running.")
    print("Look for messages like: 'Processing X/426: sap_iflow_XXXXXX'")
    
    # Check log file if it exists
    if os.path.exists("sap_iflow_pipeline.log"):
        print("✓ Log file exists")
        try:
            with open("sap_iflow_pipeline.log", 'r', encoding='utf-8') as f:
                lines = f.readlines()
                if lines:
                    print(f"  Last log entry: {lines[-1].strip()}")
        except:
            print("  Could not read log file")
    
    print("\n=== What to Expect ===")
    print("• Process takes ~35-40 minutes for 426 chunks")
    print("• Updates every 10 chunks in terminal")
    print("• Output files appear when complete")
    print("• Don't close the terminal running minimal_pipeline.py!")

if __name__ == "__main__":
    check_progress()
